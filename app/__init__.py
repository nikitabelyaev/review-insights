from pathlib import Path

from dotenv import load_dotenv

# Load settings such as ANTHROPIC_API_KEY from the project's .env file.
# Runs once, before any other app module reads the environment. Variables
# already set in the shell take priority over the file.
load_dotenv(Path(__file__).resolve().parent.parent / ".env")
