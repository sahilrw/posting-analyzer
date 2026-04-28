import pandas as pd
import re 
from sklearn.feature_extraction.text import CountVectorizer
from langdetect import detect, DetectorFactory
DetectorFactory.seed = 0

def analyze_nulls(df):
    # calculate null counts
    null_counts = df.isna().sum()

    # calculate null percentages
    null_percentages = ((null_counts / len(df)) * 100).round(2)

    # combine stats into a dataframe
    null_df = pd.DataFrame({
        'null_count': null_counts, 
        'null_percentage': null_percentages
    })

    return null_df.sort_values(by='null_percentage', ascending=False)

def analyze_desc_stats(series):
    # calculate character and word counts
    char_counts = series.str.len()
    word_counts = series.str.split().str.len()

    # combine stats into a dataframe
    stats = pd.DataFrame({
        'Character Count': char_counts.describe(),
        'Word Count': word_counts.describe()
    })

    return stats.round(2)

def get_category_distribution(df, column_name):
    # value counts
    counts = df[column_name].value_counts()

    # percentages of value counts
    percentages = (df[column_name].value_counts(normalize=True) * 100).round(2)

    # combine stats into a dataframe
    distribution_df = pd.DataFrame({
        'Count': counts,
        'Percentage (%)': percentages
    })

    return distribution_df

def get_salary_stats_by_period(df):
    salary_stats = df.groupby('pay_period')['normalized_salary'].describe()
    return salary_stats.round(2)

def sample_short_descriptions(df, word_threshold=20, num_samples=100):
    # calculate word counts 
    word_counts = df['description'].str.split().str.len()

    # filter sentences shorter than threshold
    short_df = df[word_counts < word_threshold]

    # total short descriptions and some samples
    total_count = len(short_df)
    samples = short_df['description'].head(num_samples).tolist()

    return total_count, samples

def analyze_html_presence(df, column_name='description'):
    # check for text followed or ending with < / >
    html_pattern = r'<[^>]+>|&[a-z]+;'

    # check if string contains html pattern described above
    has_html = df[column_name].str.contains(html_pattern, regex=True, na=False)

    # percentage of rows that contain the html pattern
    total_with_html = has_html.sum()
    percentage = (total_with_html / len(df) * 100).round(2)

    # sample rows containing html
    samples = df[has_html][column_name].head(20).tolist()

    # summary
    summary = pd.DataFrame({
        "count_with_html": [total_with_html], 
        "percentage": [percentage], 
    })

    # samples
    html_rows = pd.DataFrame({
        "samples": samples
    })

    return summary, html_rows

def get_language_distribution(df, column_name="description", sample_size=20000):
    # drop nulls and sample the data
    sample_df = df[column_name].dropna()
    sample_df = sample_df.sample(min(len(sample_df), sample_size))
    # detect languages using the detect function
    def safe_detect(text):
        try: 
            return detect(text)
        except:
            return 'Unknown'
        
    languages = sample_df.apply(safe_detect)
    languages_counts = languages.value_counts(normalize=True).round(4) * 100
    return languages_counts

def get_top_phrases(df, column_name="description", min_n=3, max_n=7, top_k=20, sample_size=20000):
    # drop nulls and sample the data
    clean_series = df[column_name].dropna()
    actual_sample_size = min(len(clean_series), sample_size)
    sampled_df = clean_series.sample(n=actual_sample_size, random_state=42)

    # converts text into normalized feature vectors
    # ignores english stop words like "the", "is"
    vec = CountVectorizer(ngram_range=(min_n, max_n), stop_words='english')

    # converts each text to a vector of counts
    bag_of_words = vec.fit_transform(sampled_df)

    # sum the occurrences of each n-gram
    sum_words = bag_of_words.sum(axis=0).A1

    # map words to their frequencies and convert numpy int64 to standard python int
    words = vec.get_feature_names_out()
    words_freq = [(words[i], int(sum_words[i])) for i in range(len(words))]

    # sort by frequency descending
    words_freq = sorted(words_freq, key=lambda x: x[1], reverse=True)

    return words_freq[:top_k]
