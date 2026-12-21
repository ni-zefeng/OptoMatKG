from kg.doi_normalize import normalize_study_doi


def test_wiley_slashless_filename():
    assert normalize_study_doi("10.1002adbi.201700136") == "10.1002/adbi.201700136"
    assert normalize_study_doi("10.1002adem.200700086") == "10.1002/adem.200700086"


def test_aip_slashless_filename():
    assert normalize_study_doi("10.11161.5001948") == "10.1116/1.5001948"


def test_already_canonical():
    assert normalize_study_doi("10.1116/1.5001948") == "10.1116/1.5001948"


def test_doi_prefix_stripped():
    assert normalize_study_doi("doi:10.1002/adbi.201700136") == "10.1002/adbi.201700136"
