STREAMHELP AI - SETUP AND RUNNING INSTRUCTIONS

1. Requirements
   - Windows 11
   - Python 3.11
   - A Groq API key

2. Create and activate a virtual environment
   py -3.11 -m venv .venv
   .\.venv\Scripts\Activate.ps1

3. Install dependencies
   python -m pip install --upgrade pip
   python -m pip install -r requirements.txt

4. Configure the private API key
   - Copy .env.example to a new file named .env
   - Replace your_api_key_here with the real key
   - Never upload or submit .env

5. Build the local vector index
   python prepare_data.py

   On the first run, the local embedding model will be downloaded. This may
   take several minutes depending on the connection.

6. Start the chatbot
   python chatbot.py

7. Ask questions and type exit to close.

8. Important submission rule
   Do not upload .env or .venv to OneDrive. The vector_store folder may be
   omitted because it can be regenerated with prepare_data.py.
