import sqlite3
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
import nltk
import json
from datetime import datetime
import re

try:
    nltk.download('punkt', quiet=True)
except:
    pass

class AdvancedArabicEvaluator:
    
    def __init__(self):
        self.metrics_results = []
    
    def calculate_cosine_similarity(self, text1, text2):
        vectorizer = TfidfVectorizer()
        try:
            tfidf_matrix = vectorizer.fit_transform([text1, text2])
            similarity = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:2])
            return round(similarity[0][0], 4)
        except:
            return 0.0
    
    def calculate_jaccard_similarity(self, text1, text2):
        set1 = set(text1.split())
        set2 = set(text2.split())
        intersection = len(set1.intersection(set2))
        union = len(set1.union(set2))
        return round(intersection / union, 4) if union > 0 else 0.0
    
    def calculate_levenshtein_distance(self, text1, text2):
        
        def levenshtein_distance(s1, s2):
            if len(s1) < len(s2):
                return levenshtein_distance(s2, s1)
            if len(s2) == 0:
                return len(s1)
            
            previous_row = range(len(s2) + 1)
            for i, c1 in enumerate(s1):
                current_row = [i + 1]
                for j, c2 in enumerate(s2):
                    insertions = previous_row[j + 1] + 1
                    deletions = current_row[j] + 1
                    substitutions = previous_row[j] + (c1 != c2)
                    current_row.append(min(insertions, deletions, substitutions))
                previous_row = current_row
            
            return previous_row[-1]
        
        distance = levenshtein_distance(text1, text2)
        return distance
    
    def calculate_levenshtein_normalized(self, text1, text2):
       
        def levenshtein_distance(s1, s2):
            if len(s1) < len(s2):
                return levenshtein_distance(s2, s1)
            if len(s2) == 0:
                return len(s1)
            
            previous_row = range(len(s2) + 1)
            for i, c1 in enumerate(s1):
                current_row = [i + 1]
                for j, c2 in enumerate(s2):
                    insertions = previous_row[j + 1] + 1
                    deletions = current_row[j] + 1
                    substitutions = previous_row[j] + (c1 != c2)
                    current_row.append(min(insertions, deletions, substitutions))
                previous_row = current_row
            
            return previous_row[-1]
        
        distance = levenshtein_distance(text1, text2)
        max_len = max(len(text1), len(text2))
        normalized = distance / max_len if max_len > 0 else 0.0
        return round(normalized, 4)
    
    def calculate_bleu_score(self, candidate, reference):
        try:
            reference_tokens = [reference.split()]
            candidate_tokens = candidate.split()
            smoothie = SmoothingFunction().method4
            score = sentence_bleu(reference_tokens, candidate_tokens, 
                                smoothing_function=smoothie, weights=(0.5, 0.5))
            return round(score, 4)
        except:
            return 0.0
    
    def calculate_rouge_l_score(self, candidate, reference):
        def longest_common_subsequence(text1, text2):
            words1 = text1.split()
            words2 = text2.split()
            m, n = len(words1), len(words2)
            dp = [[0] * (n + 1) for _ in range(m + 1)]
            
            for i in range(1, m + 1):
                for j in range(1, n + 1):
                    if words1[i-1] == words2[j-1]:
                        dp[i][j] = dp[i-1][j-1] + 1
                    else:
                        dp[i][j] = max(dp[i-1][j], dp[i][j-1])  
            return dp[m][n]
        
        lcs = longest_common_subsequence(candidate, reference)
        precision = lcs / len(candidate.split()) if candidate.split() else 0
        recall = lcs / len(reference.split()) if reference.split() else 0
        
        if precision + recall == 0:
            return 0.0
        
        f1_score = 2 * precision * recall / (precision + recall)
        return round(f1_score, 4)
    
    def comprehensive_evaluation(self, original_text, corrected_text, reference_text):
        clean_corrected = self.clean_text(corrected_text)
        clean_reference = self.clean_text(reference_text)
        
        cosine_sim = self.calculate_cosine_similarity(clean_corrected, clean_reference)
        jaccard_sim = self.calculate_jaccard_similarity(clean_corrected, clean_reference)
        levenshtein_distance = self.calculate_levenshtein_distance(clean_corrected, clean_reference)
        levenshtein_normalized = self.calculate_levenshtein_normalized(clean_corrected, clean_reference)
        bleu_score = self.calculate_bleu_score(clean_corrected, clean_reference)
        rouge_l_score = self.calculate_rouge_l_score(clean_corrected, clean_reference)
        
        results = {
            'original': original_text,
            'corrected': corrected_text,
            'reference': reference_text,
            'cosine_similarity': cosine_sim,           
            'jaccard_similarity': jaccard_sim,         
            'levenshtein_distance': levenshtein_distance,    
            'levenshtein_normalized': levenshtein_normalized, 
            'bleu_score': bleu_score,                  
            'rouge_l_score': rouge_l_score             
        }
        
        self.metrics_results.append(results)
        return results
    
    def clean_text(self, text):
        if not isinstance(text, str):
            return ""
        
        markers_to_remove = [
            '[مصحح]', '[GEC_FAILED]', '[GEC_ERROR]', 
            '[LLM_NO_RESULT]', '[LLM_ERROR]', 
            '[COMBINED_LLM_FAILED]', '[COMBINED_ERROR]'
        ]
        
        for marker in markers_to_remove:
            text = text.replace(marker, '')
        
        text = re.sub(r'[.,!?;:()\[\]\'"`]+', '', text)
        text = re.sub(r'\s+', ' ', text)
        text = text.strip()
        
        return text
    
    def evaluate_models(self, db_results):
        
        all_results = []
        
        for _, row in db_results.iterrows():
            original_text = row['original_text']
            corrected_text = row['corrected_text']
            reference_text = row['reference_text']
            
            results = self.comprehensive_evaluation(original_text, corrected_text, reference_text)
            results['model'] = 'database_model'  
            all_results.append(results)
        
        return pd.DataFrame(all_results)
    
    def generate_detailed_report(self, results_df):
        print("Detailed Evaluation Report")
        print("=" * 70)
        
        if len(results_df) == 0:
            print("No data to evaluate!")
            return None
        
        model_stats = results_df.groupby('model').agg({
            'cosine_similarity': 'mean',
            'jaccard_similarity': 'mean', 
            'levenshtein_distance': 'mean',
            'levenshtein_normalized': 'mean',
            'bleu_score': 'mean',
            'rouge_l_score': 'mean'
        }).round(4)
        
        print("\nPerformance Statistics:")
        print(model_stats)
        
        print(f"\nTop 5 Corrections:")
        best_corrections = results_df.nlargest(5, 'cosine_similarity')
        for i, (_, row) in enumerate(best_corrections.iterrows(), 1):
            print(f"   {i}. Cosine: {row['cosine_similarity']:.4f}")
            print(f"    Jaccard: {row['jaccard_similarity']:.4f}, BLEU: {row['bleu_score']:.4f}, ROUGE-L: {row['rouge_l_score']:.4f}")
            print(f"    Levenshtein Distance: {row['levenshtein_distance']}, Normalized: {row['levenshtein_normalized']:.4f}")
            print(f"    Original: {row['original'][:50]}..." if len(row['original']) > 50 else f"      Original: {row['original']}")
            print(f"    Corrected: {row['corrected'][:50]}..." if len(row['corrected']) > 50 else f"   Corrected: {row['corrected']}")
            print(f"    Reference: {row['reference'][:50]}..." if len(row['reference']) > 50 else f"   Reference: {row['reference']}")
            print()
        
        print(f"\nBottom 5 Corrections:")
        worst_corrections = results_df.nsmallest(5, 'cosine_similarity')
        for i, (_, row) in enumerate(worst_corrections.iterrows(), 1):
            print(f"   {i}. Cosine: {row['cosine_similarity']:.4f}")
            print(f"     Jaccard: {row['jaccard_similarity']:.4f}, BLEU: {row['bleu_score']:.4f}, ROUGE-L: {row['rouge_l_score']:.4f}")
            print(f"     Levenshtein Distance: {row['levenshtein_distance']}, Normalized: {row['levenshtein_normalized']:.4f}")
            print(f"     Original: {row['original'][:50]}..." if len(row['original']) > 50 else f"      Original: {row['original']}")
            print(f"     Corrected: {row['corrected'][:50]}..." if len(row['corrected']) > 50 else f"   Corrected: {row['corrected']}")
            print(f"     Reference: {row['reference'][:50]}..." if len(row['reference']) > 50 else f"   Reference: {row['reference']}")
            print()
        
        return model_stats

def load_results_from_db(db_path="data/evaluation_mini.db"):
    try:
        conn = sqlite3.connect(db_path)
        query = """
        SELECT 
            original_text,
            corrected_text,
            reference_text
        FROM evaluation_data 
        WHERE reference_text IS NOT NULL 
        AND reference_text != ''
        AND corrected_text IS NOT NULL
        AND original_text IS NOT NULL
        """
        
        df = pd.read_sql_query(query, conn)
        conn.close()
        
        print(f"Extracted {len(df)} records from database")
        
        if df.empty:
            print("No data in database to evaluate")
            return None
        
        return df
        
    except Exception as e:
        print(f"Error extracting data from database: {e}")
        return None

def main():
    evaluator = AdvancedArabicEvaluator()
    
    print("Starting Comprehensive Evaluation")
    print("=" * 70)
    
    db_results = load_results_from_db()
    
    if db_results is None:
        print("Error loading data from database")
        return
    
    print(f"Number of test examples: {len(db_results)}")
    print("=" * 70)
    
    results_df = evaluator.evaluate_models(db_results)
    
    metric_columns = ['cosine_similarity', 'jaccard_similarity', 'levenshtein_distance', 'levenshtein_normalized', 'bleu_score', 'rouge_l_score']
    
    print(f"   Comprehensive evaluation: {len(results_df)} examples")
    for metric in metric_columns:
        print(f"   {metric.replace('_', ' ').title()}:")
        if 'distance' in metric:
            print(f"     Average: {results_df[metric].mean():.4f} (Ideal value: 0)")
            print(f"     Standard Deviation: {results_df[metric].std():.4f}")
            print(f"     Best result: {results_df[metric].min():.4f}")
            print(f"     Worst result: {results_df[metric].max():.4f}")
        else:
            print(f"     Average: {results_df[metric].mean():.4f} (Ideal value: 1)")
            print(f"     Standard Deviation: {results_df[metric].std():.4f}")
            print(f"     Best result: {results_df[metric].max():.4f}")
            print(f"     Worst result: {results_df[metric].min():.4f}")
    
    model_stats = evaluator.generate_detailed_report(results_df)
    
    try:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        csv_filename = f'evaluation_results_db.csv'
        results_df.to_csv(csv_filename, index=False, encoding='utf-8-sig')
        print(f"\nResults saved to '{csv_filename}'")
    except Exception as e:
        print(f"Error saving results to CSV: {e}")
    
    try:
        report_filename = f'detailed_report_db.txt'
        with open(report_filename, 'w', encoding='utf-8') as f:
            f.write("Comprehensive Evaluation Report\n")
            f.write("=" * 50 + "\n")
            f.write(f"Number of examples: {len(db_results)}\n\n")
            
            f.write("Overall Statistics:\n")
            for metric in metric_columns:
                f.write(f"\n{metric.replace('_', ' ').title()}:\n")
                if 'levenshtein' in metric:
                    f.write(f"  Average: {results_df[metric].mean():.4f} (Ideal value: 0)\n")
                    f.write(f"  Standard Deviation: {results_df[metric].std():.4f}\n")
                    f.write(f"  Best result: {results_df[metric].min():.4f}\n")
                    f.write(f"  Worst result: {results_df[metric].max():.4f}\n")
                else:
                    f.write(f"  Average: {results_df[metric].mean():.4f} (Ideal value: 1)\n")
                    f.write(f"  Standard Deviation: {results_df[metric].std():.4f}\n")
                    f.write(f"  Best result: {results_df[metric].max():.4f}\n")
                    f.write(f"  Worst result: {results_df[metric].min():.4f}\n")
        
        print(f"Report saved to '{report_filename}'")
    except Exception as e:
        print(f"Error saving report: {e}")
    
    print("\nEvaluation completed!")

if __name__ == "__main__":
    main()
