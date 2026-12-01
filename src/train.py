"""Offline text classification experiment; requires trusted anonymized or synthetic CSV."""
import argparse
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline

# Local frozen Capstone artifacts live in models/ (excluded from Git).
FROZEN_MODEL_DIR = Path(__file__).resolve().parents[1] / 'models'


def _guard_frozen_output(output: Path, overwrite: bool) -> None:
    """Refuse to replace the frozen local model unless explicitly asked."""
    if overwrite or output.resolve() != FROZEN_MODEL_DIR:
        return
    if (output / 'classifier.joblib').exists():
        raise FileExistsError(
            f'{output / "classifier.joblib"} is the frozen Capstone model. '
            'Train demo models with --output-dir models/demo, or pass --overwrite deliberately.'
        )


def train(csv_path: str, output_dir: str, demo: bool = False, overwrite: bool = False):
    _guard_frozen_output(Path(output_dir), overwrite)
    df = pd.read_csv(csv_path)
    if not {'text', 'label'}.issubset(df.columns):
        raise ValueError('CSV must contain text and label columns')
    df = df[['text', 'label']].dropna()
    df['text'] = df['text'].astype(str).str.strip()
    df['label'] = df['label'].astype(str).str.strip()
    df = df[(df['text'] != '') & (df['label'] != '')].drop_duplicates(subset=['text'])
    counts = df['label'].value_counts()
    if len(counts) < 2 or counts.min() < 4:
        raise ValueError('Need >=2 classes and >=4 unique examples per class')
    x_train, x_test, y_train, y_test = train_test_split(
        df['text'], df['label'], test_size=0.25, random_state=42, stratify=df['label']
    )
    estimators = {
        'dummy': make_pipeline(TfidfVectorizer(), DummyClassifier(strategy='most_frequent')),
        'logreg': make_pipeline(TfidfVectorizer(ngram_range=(1, 2)), LogisticRegression(max_iter=2000, class_weight='balanced', random_state=42)),
    }
    labels = sorted(counts.index.tolist())
    metrics = {'data_source': 'synthetic_demo' if demo else 'user_supplied_not_independently_verified',
               'sample_count': len(df), 'train_count': len(x_train), 'test_count': len(x_test),
               'class_distribution': counts.to_dict(), 'models': {}}
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    for name, model in estimators.items():
        model.fit(x_train, y_train)
        predicted = model.predict(x_test)
        metrics['models'][name] = {
            'macro_f1': float(f1_score(y_test, predicted, average='macro', zero_division=0)),
            'classification_report': classification_report(y_test, predicted, output_dict=True, zero_division=0),
            'confusion_matrix': confusion_matrix(y_test, predicted, labels=labels).tolist(),
            'labels': labels,
        }
        print(f'{name}: macro-F1={metrics["models"][name]["macro_f1"]:.3f}')
    joblib.dump(estimators['logreg'], output / 'classifier.joblib')
    (output / 'metrics.json').write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'Saved offline artifacts in {output}. Load joblib files only from trusted sources.')
    return metrics


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('csv_path')
    parser.add_argument('--output-dir', default='models')
    parser.add_argument('--demo', action='store_true', help='Mark all reported metrics as synthetic demonstration only')
    parser.add_argument('--overwrite', action='store_true', help='Allow replacing the frozen model in models/ (not for normal use)')
    args = parser.parse_args()
    train(args.csv_path, args.output_dir, demo=args.demo, overwrite=args.overwrite)
