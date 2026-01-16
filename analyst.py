import os
import pandas as pd
import pymongo
from openai import OpenAI
from anthropic import Anthropic
import json
from dotenv import load_dotenv
import matplotlib.pyplot as plt
import seaborn as sns
import re

load_dotenv()

class AirbnbAnalyst:
    def __init__(self, connection_string="mongodb://localhost:27017/"):
        self.client = pymongo.MongoClient(connection_string)
        self.db_name = "sample_airbnb"
        self.collection_name = "listingsAndReviews"
        self.db = self.client[self.db_name]
        self.collection = self.db[self.collection_name]

    def check_connection(self):
        try:
            # Check if database exists
            if self.db_name not in self.client.list_database_names():
                # Fallback check - sometimes user might have named it differently or it's a shared cluster
                print(f"Warning: Database '{self.db_name}' not found in {self.client.list_database_names()}")
                return False
            
            # Check if collection exists
            if self.collection_name not in self.db.list_collection_names():
                 print(f"Warning: Collection '{self.collection_name}' not found in {self.db.list_collection_names()}")
                 return False
            
            count = self.collection.count_documents({})
            print(f"Connected to {self.db_name}.{self.collection_name}. found {count} documents.")
            return True
        except Exception as e:
            print(f"Connection error: {e}")
            return False

    def fetch_data(self, limit=1000):
        """Fetches data from MongoDB. if limit is 0 or None, fetches all."""
        projection = {
            'name': 1, 'summary': 1, 'price': 1, 'property_type': 1, 
            'room_type': 1, 'accommodates': 1, 'bedrooms': 1, 'beds': 1, 
            'number_of_reviews': 1, 'review_scores': 1, 'address': 1
        }
        
        if limit and limit > 0:
            cursor = self.collection.find({}, projection).limit(limit)
        else:
            cursor = self.collection.find({}, projection)
        
        # Convert to list first, then DataFrame
        data_list = list(cursor)
        df = pd.DataFrame(data_list)
        
        # Clean price (Decimal128 to float)
        if 'price' in df.columns:
            df['price'] = df['price'].apply(lambda x: float(str(x)) if x else 0.0)
            
        return df

    def analyze_stats(self, df):
        """Generates statistical summary of the dataframe."""
        if df.empty:
            return "No data available."

        stats = {
            "total_listings": len(df),
            "avg_price": df['price'].mean(),
            "min_price": df['price'].min(),
            "max_price": df['price'].max(),
            "avg_accommodates": df['accommodates'].mean(),
            "avg_reviews": df['number_of_reviews'].mean() if 'number_of_reviews' in df.columns else 0,
            "property_types": df['property_type'].value_counts().to_dict(),
            "room_types": df['room_type'].value_counts().to_dict()
        }
        return stats

    def generate_plots(self, df):
        """Generates a list of image paths for the dashboard."""
        plot_paths = []
        
        if df.empty:
            return plot_paths

        # Ensure directory exists
        plot_dir = "static/plots"
        os.makedirs(plot_dir, exist_ok=True)

        # Set style (optional)
        try:
           sns.set_theme(style="whitegrid")
        except:
           pass

        # 1. Price Distribution (Histogram)
        # Filter extreme outliers for better visualization (e.g., > 95th percentile)
        upper_limit = df['price'].quantile(0.95)
        filtered_df = df[df['price'] <= upper_limit]
        
        fig1, ax1 = plt.subplots(figsize=(10, 6))
        sns.histplot(filtered_df['price'], bins=30, kde=True, ax=ax1, color='skyblue')
        ax1.set_title(f'Price Distribution (95% percentile, < ${upper_limit:.0f})')
        ax1.set_xlabel('Price ($)')
        ax1.set_ylabel('Count')
        
        path1 = os.path.join(plot_dir, "price_dist.png")
        fig1.savefig(path1)
        plt.close(fig1)
        plot_paths.append(os.path.abspath(path1))

        # 2. Property Types (Bar Chart) - Top 10
        fig2, ax2 = plt.subplots(figsize=(10, 6))
        top_props = df['property_type'].value_counts().head(10)
        sns.barplot(x=top_props.values, y=top_props.index, ax=ax2, palette='viridis')
        ax2.set_title('Top 10 Property Types')
        ax2.set_xlabel('Count')
        
        path2 = os.path.join(plot_dir, "property_types.png")
        fig2.savefig(path2)
        plt.close(fig2)
        plot_paths.append(os.path.abspath(path2))

        # 3. Room Type Distribution (Pie Chart)
        fig3, ax3 = plt.subplots(figsize=(8, 8))
        room_counts = df['room_type'].value_counts()
        ax3.pie(room_counts, labels=room_counts.index, autopct='%1.1f%%', startangle=140, colors=sns.color_palette('pastel'))
        ax3.set_title('Room Type Distribution')
        
        path3 = os.path.join(plot_dir, "room_types.png")
        fig3.savefig(path3)
        plt.close(fig3)
        plot_paths.append(os.path.abspath(path3))
        
        return plot_paths

    def generate_narrative(self, stats, provider="OpenAI", model_name=None):
        """Generates a text summary using the selected LLM provider and model."""
        
        stats_str = json.dumps(stats, indent=2)
        prompt = f"""
        You are an expert real estate data analyst. Analyze the following statistics from a sample of Airbnb listings.
        Provide a professional executive summary of the market conditions, pricing trends, and inventory composition.
        Identify any interesting patterns (e.g., dominance of certain property types, price range spread).
        
        Data:
        {stats_str}
        
        Format output as a Markdown report.
        """

        try:
            if provider == "OpenAI":
                api_key = os.getenv("OPENAI_API_KEY")
                if not api_key: return "## Analysis Summary\n\n*Error: OPENAI_API_KEY not found in .env*"
                
                client = OpenAI(api_key=api_key)
                response = client.chat.completions.create(
                    model=model_name if model_name else "gpt-3.5-turbo",
                    messages=[
                        {"role": "system", "content": "You are a helpful analyst."},
                        {"role": "user", "content": prompt}
                    ]
                )
                return response.choices[0].message.content

            elif provider == "Anthropic":
                api_key = os.getenv("ANTHROPIC_API_KEY")
                if not api_key: return "## Analysis Summary\n\n*Error: ANTHROPIC_API_KEY not found in .env*"
                
                client = Anthropic(api_key=api_key)
                message = client.messages.create(
                    model=model_name if model_name else "claude-3-opus-20240229",
                    max_tokens=1024,
                    messages=[
                        {"role": "user", "content": prompt}
                    ]
                )
                return message.content[0].text

            elif provider == "DeepSeek":
                api_key = os.getenv("DEEPSEEK_API_KEY")
                if not api_key: return "## Analysis Summary\n\n*Error: DEEPSEEK_API_KEY not found in .env*"
                
                client = OpenAI(api_key=api_key, base_url="https://api.deepseek.com")
                response = client.chat.completions.create(
                    model="deepseek-chat",
                    messages=[
                        {"role": "system", "content": "You are a helpful analyst."},
                        {"role": "user", "content": prompt}
                    ]
                )
                return response.choices[0].message.content

            else:
                return f"## Error\nUnknown provider: {provider}"

        except Exception as e:
            return f"Error generating narrative with {provider}: {str(e)}"

    def save_report(self, content, filename="assessment.md"):
        with open(filename, "w") as f:
            f.write(content)
        return os.path.abspath(filename)

    def ask_question(self, question, provider="OpenAI", model_name=None):
        """Translates NL question to Mongo Aggregation Pipeline, executes it, and synthesizes answer."""
        
        # 1. Schema Description for the LLM
        schema_desc = """
        Collection: listingsAndReviews
        Fields:
        - listing_url: string (URL)
        - name: string (Title)
        - summary: string
        - space: string (Description of space)
        - description: string (Full description)
        - neighborhood_overview: string
        - notes: string
        - transit: string
        - access: string
        - interaction: string
        - house_rules: string
        - property_type: string (e.g. 'House', 'Apartment')
        - room_type: string (e.g. 'Entire home/apt')
        - bed_type: string (e.g. 'Real Bed')
        - minimum_nights: string
        - maximum_nights: string
        - cancellation_policy: string (e.g. 'moderate', 'strict')
        - last_scraped: date
        - calendar_last_scraped: date
        - first_review: date
        - last_review: date
        - accommodates: number (capacity)
        - bedrooms: number
        - beds: number
        - number_of_reviews: number
        - review_scores.review_scores_rating: number (0-100)
        - address.market: string (city/area, e.g. 'Porto', 'Barcelona')
        """
        
        prompt = f"""
        You are a MongoDB expert. Convert the following natural language question into a VALID MongoDB Aggregation Pipeline (JSON list).
        Return ONLY the JSON string (a list of stage objects). Do not include markdown formatting like ```json or ```.
        
        Schema:
        {schema_desc}
        
        Question: "{question}"
        
        Rules:
        1. Use $match for filtering.
        2. Use $sort for sorting (e.g., {{ "$sort": {{ "price": -1 }} }} for most expensive).
        3. For listing searches (finding specific apts), limit to 5.
        4. For grouping/distinct values (e.g. list property types), limit to 50.
        5. ALWAYS include a $limit stage.
        
        Example: "Find 3 bedroom houses in Porto sorted by price descending"
        Response: [
            {{ "$match": {{ "bedrooms": 3, "property_type": "House", "address.market": "Porto" }} }},
            {{ "$sort": {{ "price": -1 }} }},
            {{ "$limit": 5 }}
        ]
        """
        
        try:
            # Step 1: Generate Query
            raw_response = ""
            if provider == "OpenAI" or provider == "DeepSeek":
                base_url = "https://api.deepseek.com" if provider == "DeepSeek" else None
                api_key = os.getenv("DEEPSEEK_API_KEY") if provider == "DeepSeek" else os.getenv("OPENAI_API_KEY")
                client = OpenAI(api_key=api_key, base_url=base_url)
                
                response = client.chat.completions.create(
                    model="deepseek-chat" if provider == "DeepSeek" else (model_name if model_name else "gpt-3.5-turbo"),
                    messages=[{"role": "user", "content": prompt}]
                )
                raw_response = response.choices[0].message.content
                
            elif provider == "Anthropic":
                api_key = os.getenv("ANTHROPIC_API_KEY")
                client = Anthropic(api_key=api_key)
                msg = client.messages.create(
                    model=model_name if model_name else "claude-3-opus-20240229",
                    max_tokens=1024,
                    messages=[{"role": "user", "content": prompt}]
                )
                raw_response = msg.content[0].text
                
            # Clean response (remove markdown if present)
            raw_response = re.sub(r'```json|```', '', raw_response).strip()
            
            # Parse Query
            pipeline = json.loads(raw_response)
            
            # Add projection to keep context small (if not already projected, but pipeline usually returns full docs)
            # We can add a $project stage manually or just let it fly if limit is 5. 
            # Let's verify if the LLM added limit. If not, force it.
            has_limit = any("$limit" in stage for stage in pipeline)
            if not has_limit:
                pipeline.append({ "$limit": 5 })
            
            # Step 2: Execute Aggregation
            # We only apply the default projection if the pipeline is a simple fetch (only match/sort/limit/skip)
            # If the user asks for a count or group, we shouldn't project specific fields as they might not exist.
            is_simple_fetch = all(list(stage.keys())[0] in ["$match", "$sort", "$limit", "$skip"] for stage in pipeline)
            
            if is_simple_fetch:
                pipeline.append({
                    "$project": {
                        'name': 1, 'price': 1, 'property_type': 1, 'bed_type': 1, 'address.market': 1, 'summary': 1, 'listing_url': 1,
                        'cancellation_policy': 1, 'accommodates': 1, 'bedrooms': 1, 'beds': 1, 'minimum_nights': 1, 'house_rules': 1
                    }
                })
            
            cursor = self.collection.aggregate(pipeline)
            results = list(cursor)
            
            # Step 3: Synthesize Answer
            if not results:
                return f"I couldn't find any listings matching that criteria.\n\nQuery used: `{json.dumps(pipeline)}`"
                
            context = json.dumps(results, default=str, indent=2)
            
            synthesis_prompt = f"""
            User Question: "{question}"
            Database Results:
            {context}
            
            Please answer the user's question based on these results. Cite specific listings if relevant.
            """
            
            final_answer = ""
            if provider == "OpenAI" or provider == "DeepSeek":
                 # Reuse client
                 response = client.chat.completions.create(
                    model="deepseek-chat" if provider == "DeepSeek" else (model_name if model_name else "gpt-3.5-turbo"),
                    messages=[{"role": "user", "content": synthesis_prompt}]
                )
                 final_answer = response.choices[0].message.content
            elif provider == "Anthropic":
                 # Reuse client
                 msg = client.messages.create(
                    model=model_name if model_name else "claude-3-opus-20240229",
                    max_tokens=1024,
                    messages=[{"role": "user", "content": synthesis_prompt}]
                )
                 final_answer = msg.content[0].text
                 
            return final_answer + f"\n\n*(Query used: `{json.dumps(pipeline)}`)*"

        except Exception as e:
            return f"Error processing question: {str(e)}"
