import re

def clean_text(text):
    """
    Cleans raw text by:
    - Lowercasing the text
    - Removing HTML tags (like <br />)
    - Removing special characters, punctuation, and digits
    - Standardizing whitespaces
    """
    if not isinstance(text, str):
        return ""
    
    # Lowercase
    text = text.lower()
    
    # Remove HTML tags
    text = re.sub(r'<[^>]*>', ' ', text)
    
    # Remove special characters, punctuation and numbers, keeping only letters
    text = re.sub(r'[^a-zA-Z\s]', ' ', text)
    
    # Standardize whitespace
    text = re.sub(r'\s+', ' ', text).strip()
    
    return text
