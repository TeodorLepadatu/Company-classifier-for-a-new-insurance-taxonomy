import pandas as pd
import numpy as np
import ast
import sys
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# increase recursion depth for ast.literal_eval on very complex "tags" strings
sys.setrecursionlimit(2000)


def parse_tags(tags_str: str) -> str:
    """
    Safely parses a string representation of a list into a single,
    period-separated string for better TF-IDF processing.
    """
    try:
        # ast.literal_eval is the safe way to evaluate a string that contains a Python literal (like a list)
        tags_list = ast.literal_eval(tags_str)
        if isinstance(tags_list, list):
            # join tags into a 'sentence'
            return '. '.join(tags_list)
        return ""
    except (ValueError, SyntaxError, MemoryError, RecursionError):
        return ""


def classify_company_tfidf(scores: np.ndarray, labels: list, floor: float = 0.15, factor: float = 0.8) -> list:
    """
    Applies the dynamic, relative threshold logic to TF-IDF scores.

    A label is a match if its score is:
    1. Above the absolute floor (minimum relevance).
    2. Within a factor of the best score (relative confidence).
    """
    max_score = np.max(scores)

    # if the absolute best score is below the floor, classify as empty
    if max_score < floor:
        return []
    # this means it has nothing to do with insurance


    dynamic_threshold = max(floor, max_score * factor)

    matched_indices = np.where(scores >= dynamic_threshold)[0]

    matched_labels = [labels[i] for i in matched_indices]

    return matched_labels



def main():

    try:
        df_companies = pd.read_csv("ml_insurance_challenge.csv")
        df_taxonomy = pd.read_csv("insurance_taxonomy - insurance_taxonomy.csv")
        taxonomy_labels = df_taxonomy['label'].tolist()
    except FileNotFoundError as e:
        print(
            f"Error: {e}. Make sure 'ml_insurance_challenge.csv' and 'insurance_taxonomy - insurance_taxonomy.csv' are in the same directory.")
        return
    except Exception as e:
        print(f"An error occurred loading files: {e}")
        return

    # fill NaNs before applying functions to avoid errors
    df_companies['business_tags'] = df_companies['business_tags'].fillna('[]')
    df_companies['description'] = df_companies['description'].fillna('')
    df_companies['sector'] = df_companies['sector'].fillna('')
    df_companies['category'] = df_companies['category'].fillna('')
    df_companies['niche'] = df_companies['niche'].fillna('')

    df_companies['tags_str'] = df_companies['business_tags'].apply(parse_tags)

    # create the combined signature for each company
    df_companies['combined_text'] = (
            df_companies['tags_str'] + ". " +
            df_companies['sector'] + ". " +
            df_companies['category'] + ". " +
            df_companies['niche'] + ". " +
            df_companies['description']
    )

    company_texts = df_companies['combined_text'].tolist()

    corpus = taxonomy_labels + company_texts

    vectorizer = TfidfVectorizer(stop_words='english', lowercase=True)
    vectorizer.fit(corpus)

    label_vectors = vectorizer.transform(taxonomy_labels)
    company_vectors = vectorizer.transform(company_texts)

    sim_matrix = cosine_similarity(company_vectors, label_vectors)

    df_companies['insurance_label'] = [classify_company_tfidf(scores, taxonomy_labels) for scores in sim_matrix]

    final_df = df_companies[['description', 'business_tags', 'sector', 'category', 'niche', 'insurance_label']]

    try:
        final_df.to_csv("annotated_company_list.csv", index=False)
        print("Annotated file saved to 'annotated_company_list.csv'")
    except Exception as e:
        print(f"Error saving file: {e}")


if __name__ == "__main__":
    main()