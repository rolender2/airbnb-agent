import pymongo

def check_db():
    try:
        client = pymongo.MongoClient("mongodb://localhost:27017/")
        dbs = client.list_database_names()
        print("Databases:", dbs)
        
        for db_name in dbs:
            if db_name in ['admin', 'local', 'config']:
                continue
            db = client[db_name]
            print(f"\nDatabase: {db_name}")
            cols = db.list_collection_names()
            print("Collections:", cols)
            
            for col_name in cols:
                count = db[col_name].count_documents({})
                print(f"  Collection: {col_name}, Count: {count}")
                if count > 0:
                    print("  Sample document:")
                    print(db[col_name].find_one())

    except Exception as e:
        print("Error:", e)

if __name__ == "__main__":
    check_db()
