import pandas as pd
import re
import html
from tqdm import tqdm
from langdetect import detect, DetectorFactory

tqdm.pandas()

def drop_null_description(df, column_name="description"):
    # drop null descriptions
    df = df.dropna(subset=[column_name]).copy()
    return df

def remove_short_descriptions(df, column_name="description", word_threshold=20):
    # word count of the descriptions
    word_counts = df[column_name].astype(str).str.split().str.len()

    # filter words based on the word threshold
    df_filtered = df[word_counts >=word_threshold].copy()
    return df_filtered

def filter_english_only(df, column_name="description"):
    # detect english descriptions
    def is_english(text):
        try:
            return detect(str(text)) == "en"
        except:
            return False
        
    # keep only en descriptions
    mask = df[column_name].progress_apply(is_english)
    return df[mask].copy()

def remove_html_tags(df, column_name="description"):
    df = df.copy()
    # strip html tags and convert html entities
    def clean_html(text):
        if not isinstance(text, str):
            return text
        
        # unescape html entities
        text = html.unescape(text)

        # remove html tags
        text = re.sub(r'<[^>]+>', ' ', text)
        return text
    
    df[column_name] = df[column_name].progress_apply(clean_html)
    return df

def normalize_unicode_chars(df, column_name="description"):
    df = df.copy()

    def normalize_text(text):
        if not isinstance(text, str):
            return text

        # normalize common ascii characters   
        text = text.replace('\u2018', "'").replace('\u2019', "'") # Left/Right single quotes
        text = text.replace('\u201c', '"').replace('\u201d', '"') # Left/Right double quotes
        text = text.replace('\u2013', '-').replace('\u2014', '-') # En/Em dashes
        text = text.replace('\xa0', ' ') # non-breaking spaces
        text = text.replace('\u2022', '-') # bullet point
        text = text.replace("\\'", "'")
        return text
    
    df[column_name] = df[column_name].progress_apply(normalize_text)
    return df


def normalize_whitespace(df, column_name='description'):
    df = df.copy()

    def clean_space(text):
        if not isinstance(text, str):
            return text
        
        # add '. ' if sentence doesn't end in punctuation
        # else add a space(' ') only 
        def handle_newlines(match):
            pos = match.start()
            if pos > 0 and text[pos-1] not in '.!?':
                return '. '
            return ' '
        
        # replaces newlines with above logic
        text = re.sub(r'[\r\n]+', handle_newlines, text)

        # collapse tabs, extra spaces into one a single space
        text = re.sub(r'[ \t]+', ' ', text)
        
        return text.strip()
    
    df[column_name] = df[column_name].progress_apply(clean_space)
    return df

# master function
def run_cleaning_pipeline(df, column_name="description", skip_lang_detect=False):
    print(f"Initial rows: {len(df)}")

    # nulls
    df_clean = drop_null_description(df, column_name)
    print(f"After dropping nulls: {len(df_clean)}")

    # short descriptons
    df_clean = remove_short_descriptions(df_clean, column_name)
    print(f"After dropping short descriptions: {len(df_clean)}")

    # language
    if not skip_lang_detect:
        print(f"Detecting langugage (this may take a while...)")
        df_clean = filter_english_only(df_clean, column_name)
        print(f"After filtering non-english: {len(df_clean)}")
    else: 
        print(f"Skipping language detect for speed")

    # html removal
    df_clean = remove_html_tags(df_clean, column_name)

    # unicode normalization
    df_clean = normalize_unicode_chars(df_clean, column_name)
    
    # whitespace normalization
    df_clean = normalize_whitespace(df_clean, column_name)
    print(f"Total rows after cleanup: {len(df_clean)}")

    return df_clean