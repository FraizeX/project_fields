from aiops.core.parsing import parse_line


def test_parse_hdfs_line():
    line = "081109 203518 143 INFO dfs.DataNode$DataXceiver: Receiving block blk_1 src: /1.2.3.4:5"
    r = parse_line(line, 1)
    assert r.is_parsed
    assert r.timestamp == "081109 203518"
    assert r.level == "INFO"
    assert "Receiving block" in r.message


def test_unparseable_line_kept_raw():
    r = parse_line("???", 1)
    assert not r.is_parsed
    assert r.raw == "???"
