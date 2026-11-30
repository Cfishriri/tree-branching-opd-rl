from types import SimpleNamespace

from datasets import Dataset

from w2s.data import load_examples


def test_offline_parquet_keeps_splits_and_records_hashes(tmp_path):
    Dataset.from_dict({'question': ['train one', 'train two', 'train three'],
                       'answer': ['#### 1', '#### 2', '#### 3']}).to_parquet(tmp_path / 'train.parquet')
    Dataset.from_dict({'question': ['test only'], 'answer': ['#### 9']}).to_parquet(tmp_path / 'test.parquet')

    class Tokenizer:
        def apply_chat_template(self, messages, **kwargs):
            return [ord(c) for c in messages[-1]['content']]

    args = SimpleNamespace(smoke=False, data_dir=tmp_path, data_revision='local-test',
                           data_seed=123, train_size=2, eval_size=1, max_prompt_tokens=512)
    train, test, info = load_examples(args, Tokenizer())
    assert len(train) == 2 and len(test) == 1
    assert all(row['answer'] != '#### 9' for row in train)
    assert test[0]['answer'] == '#### 9'
    assert len(info['local_file_sha256']) == 2
    assert all(len(value) == 64 for value in info['local_file_sha256'].values())
    args.train_offset, args.train_size = 2, 1
    later, _, _ = load_examples(args, Tokenizer())
    assert {x['id'] for x in train}.isdisjoint(x['id'] for x in later)
    assert later[0]['id'] == 'train/shuffled/2'
    args.train_offset, args.train_size, args.development_eval = 1, 1, True
    fitted, development, info = load_examples(args, Tokenizer())
    assert [r['id'] for r in fitted] == ['train/shuffled/1']
    assert [r['id'] for r in development] == ['train/shuffled/2']
    assert info['evaluation_split'] == 'train_development'
    assert fitted[0]['answer'] != '#### 9' and development[0]['answer'] != '#### 9'
