Online Course Recommender

This is a small Streamlit project. It suggests courses based on a learning goal, current level and available time.

Files:
- app.py: main code
- course_catalogue.csv: sample courses
- requirements.txt: packages needed

To run:
1. Install the packages with: pip install -r requirements.txt
2. Copy .env.example to .env and add your NEW Groq API key.
3. Run: streamlit run app.py

The model is set to openai/gpt-oss-120b. Do not upload your .env file to GitHub.
The CSV contains sample data for this project.
