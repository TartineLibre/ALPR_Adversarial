from platejammer.config import Config
print("Testing Config instantiation...")
try:
    c = Config()
    print(f"Config instantiated: {c}")
except Exception as e:
    print(f"Error: {e}")
print("Test complete.")
