# Company classifier for Insurance Taxonomy

This project provides a robust, scalable pipeline to classify a list of companies against a static insurance taxonomy.

Given no ground-truth, this uses NLP techniques for a unsupervised matching problem.

## Chosen Approach

I am using a combination of TF-IDF vectorization and cosine similarity to match company descriptions to taxonomy categories. The steps are as follows:

1. **Feature preparation**
   
I create a "signature" for each company  by concatenating its name, description, and tags. This provides a richer context for matching.

2. **Vectorization**

I use TF-IDF vectorization to find the most important and specific keywords.

3. **Similarity Calculation**

I convert every company and every label into a TF-IDF vector. Cosine Similarity measures the "topical direction" of these vectors. It calculates a score from 0 to 1 for every company-label pair, resulting in a large matrix of scores.

4. **Judgement**

This is the custom logic that makes the final decision. It looks at the 220 scores for each company and applies two critical rules:
- The relevance filter (the absolute floor) is used to see if the company has anything to do with insurance. If it doesn't the label will be "[]". The default value is subject to change based on the data distribution and situation.
- The confidence filter (filter=0.8) is applied only if the relevance filter is passed. It finds the company's best score and we check the labels that are almost as good as the best. This allows the solution to be multi-label.

## Strengths and Weaknesses

**Strengths:**
- Unsupervised: No need for labeled training data.
- Scalable: Can handle large datasets efficiently. This entire pipeline can run on millions of records in minutes.
- Filters Noise: The floor is extremely effective at filtering out irrelevant companies.
- Finds Obvious Matches: It perfectly matches companies that share direct keywords (e.g., "Pipeline Construction" -> [Pipeline Construction Services]).

**Weaknesses:**
- Misses Subtlety: It may miss companies that are relevant but don't share obvious keywords (due to the lack of undertanding of context).