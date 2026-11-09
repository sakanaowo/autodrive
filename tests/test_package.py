import tagdrive


def test_package_exposes_version():
    assert isinstance(tagdrive.__version__, str) and tagdrive.__version__
