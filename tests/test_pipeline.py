import csv
from pathlib import Path

import pytest
from src.generate_demo_data import generate
from src.train import train


def test_generator_and_training(tmp_path):
    csv_path = tmp_path / 'demo.csv'
    generate(csv_path, 12)
    metrics = train(str(csv_path), str(tmp_path / 'models'), demo=True)
    assert metrics['data_source'] == 'synthetic_demo'
    assert metrics['sample_count'] == 48
    assert (tmp_path / 'models' / 'classifier.joblib').exists()
    assert 0 <= metrics['models']['logreg']['macro_f1'] <= 1


def test_missing_columns(tmp_path):
    csv_path = tmp_path / 'bad.csv'
    csv_path.write_text('message,category\na,b\n', encoding='utf-8')
    with pytest.raises(ValueError, match='text and label'):
        train(str(csv_path), str(tmp_path / 'models'))


def test_duplicate_text_removed(tmp_path):
    csv_path = tmp_path / 'dupes.csv'
    with csv_path.open('w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['text', 'label'])
        for label in ['a', 'b']:
            for i in range(8):
                w.writerow([f'{label} unique {i}', label])
        w.writerow(['a unique 0', 'a'])
    metrics = train(str(csv_path), str(tmp_path / 'models'), demo=True)
    assert metrics['sample_count'] == 16
