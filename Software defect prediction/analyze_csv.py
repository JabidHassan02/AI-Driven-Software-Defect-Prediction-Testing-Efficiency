import csv
import os

base = 'd:/all reseach/B_Reseach/thesis/results/tables/'
files = [
    'final_baseline_vs_improved_summary_valid.csv',
    'final_cpdp_wpdp_summary_valid.csv',
    'final_model_metric_summary_valid.csv',
    'table_mean_metrics_per_model_valid.csv',
    'cpdp_vs_wpdp_valid_comparison.csv',
    'table_improved_vs_baseline_valid.csv',
    'table_best_improved_per_dataset_valid.csv'
]

for f in files:
    path = os.path.join(base, f)
    if os.path.exists(path):
        with open(path, newline='', encoding='utf-8') as csvfile:
            reader = list(csv.reader(csvfile))
            if not reader:
                continue
            print(f'\n--- {f} ---')
            header = reader[0]
            print('| ' + ' | '.join(header) + ' |')
            print('|' + '|'.join(['---'] * len(header)) + '|')
            for row in reader[1:10]:
                print('| ' + ' | '.join(row) + ' |')
