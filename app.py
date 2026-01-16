import gradio as gr
import os
from analyst import AirbnbAnalyst
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

def run_analysis(provider, model_name, limit, use_full_data):
    try:
        analyst = AirbnbAnalyst()
        if not analyst.check_connection():
            return "## Error\nCould not connect to MongoDB. Please check if the database server is running.", "", []
        
        # Determine effective limit
        effective_limit = 0 if use_full_data else int(limit)
        
        # Fetch Data
        df = analyst.fetch_data(limit=effective_limit)
        if df.empty:
            return "## No Data Found\nNo listings found in the database.", "", []
            
        # Analyze & Plot
        stats = analyst.analyze_stats(df)
        plots = analyst.generate_plots(df)
        report_content = analyst.generate_narrative(stats, provider=provider, model_name=model_name)
        
        # Save report
        file_path = analyst.save_report(report_content)
        
        return report_content, file_path, plots
        
    except Exception as e:
        return f"## Error\nAn unexpected error occurred: {str(e)}", "", []

def chat_response(message, history, provider, model_name):
    analyst = AirbnbAnalyst()
    if not analyst.check_connection():
        return "Error: Could not connect to database."
    return analyst.ask_question(message, provider=provider, model_name=model_name)

def update_models(provider):
    if provider == "OpenAI":
        return gr.Dropdown(choices=["gpt-4o", "gpt-4-turbo", "gpt-3.5-turbo"], value="gpt-3.5-turbo", interactive=True)
    elif provider == "Anthropic":
        return gr.Dropdown(choices=["claude-3-opus-20240229", "claude-3-sonnet-20240229", "claude-3-haiku-20240307"], value="claude-3-opus-20240229", interactive=True)
    elif provider == "DeepSeek":
        return gr.Dropdown(choices=["deepseek-chat", "deepseek-coder"], value="deepseek-chat", interactive=True)
    return gr.Dropdown(choices=[], value=None)

def create_ui():
    with gr.Blocks(title="Airbnb Analyst Agent") as app:
        gr.Markdown("# Airbnb Analyst Agent 🏠")
        gr.Markdown("This agent analyzes Airbnb listing data from your local MongoDB using your configured AI provider.")
        
        with gr.Row():
             with gr.Column():
                 provider_dropdown = gr.Dropdown(
                        choices=["OpenAI", "Anthropic", "DeepSeek"],
                        value="OpenAI",
                        label="AI Provider",
                        info="Select the AI provider for Analysis and Chat."
                 )
             with gr.Column():
                 model_dropdown = gr.Dropdown(
                        choices=["gpt-4o", "gpt-4-turbo", "gpt-3.5-turbo"],
                        value="gpt-3.5-turbo",
                        label="Model",
                        info="Select the specific model version."
                 )
        
        provider_dropdown.change(fn=update_models, inputs=provider_dropdown, outputs=model_dropdown)


        with gr.Tabs():
            with gr.Tab("Market Analysis"):
                with gr.Row():
                    with gr.Column(scale=1):
                        use_full_data = gr.Checkbox(
                            label="Analyze Full Dataset", 
                            value=False,
                            info="Check this to analyze ALL listings (bypasses slider)."
                        )

                        limit_slider = gr.Slider(
                            label="Sample Size Limit",
                            minimum=10, 
                            maximum=5000, 
                            value=100, 
                            step=10,
                            info="Used only if 'Analyze Full Dataset' is unchecked."
                        )
                        
                        analyze_btn = gr.Button("Run Analysis", variant="primary")
                    
                    with gr.Column(scale=2):
                        report_display = gr.Markdown(label="Analysis Report")
                        file_output = gr.File(label="Download Report")

                gr.Markdown("## Visualizations")
                with gr.Row():
                     plot_gallery = gr.Gallery(label="Data Charts", columns=2, height="auto")

                analyze_btn.click(
                    fn=run_analysis,
                    inputs=[provider_dropdown, model_dropdown, limit_slider, use_full_data],
                    outputs=[report_display, file_output, plot_gallery]
                )
            
            with gr.Tab("Chat with Data"):
                gr.Markdown("Ask specific questions about the listings (e.g., 'Find 3 bedroom apartments under $100').")
                chat_interface = gr.ChatInterface(
                    fn=chat_response,
                    additional_inputs=[provider_dropdown, model_dropdown]
                )

    return app

if __name__ == "__main__":
    ui = create_ui()
    ui.launch(server_name="0.0.0.0", server_port=7860)
