import json
import pytest
import fine_tune_cached as training


def test_all_training_selection_excludes_held_out_and_requires_refit(tmp_path):
    path=tmp_path/'manifest.json'
    episodes=[dict(id=name,split=split,records=[{}]) for name,split in [('a','train'),('b','train'),('held','test')]]
    path.write_text(json.dumps({'episodes':episodes}))
    data=training.select_training_dataset(path,'all')
    assert [e['id'] for e in data.episodes]==['a','b']
    assert len(data.index)==2
    with pytest.raises(ValueError,match='normalization'):training.check_normalization_scope({'normalization_episodes':['a']},data,False)
    assert training.check_normalization_scope({'normalization_episodes':['a']},data,True)==['a','b']
    one=training.select_training_dataset(path,'a')
    assert training.check_normalization_scope({'normalization_episodes':['a']},one,False)==['a']
    with pytest.raises(ValueError):training.select_training_dataset(path,'held')
