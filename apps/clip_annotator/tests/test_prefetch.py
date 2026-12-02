from clip_annotator.app import create_app
from clip_annotator.index_db import IndexDb
from clip_annotator.publish import build_local_index
from clip_annotator.store import LocalDirStore
from clip_annotator.videos import Prefetcher

ANA = "a" * 40


def as_(token):
    return {"X-Annotator-Token": token}


class RecordingSource:
    def __init__(self, fail=()):
        self.calls, self.fail = [], set(fail)

    def path(self, ref):
        self.calls.append(ref)
        if ref in self.fail:
            raise RuntimeError("drive down")
        return ref


def test_prefetcher_warms_each_ref_in_order():
    source = RecordingSource()
    prefetcher = Prefetcher(source, start=False)
    prefetcher.submit(["a", "b", "c"])
    prefetcher.run_pending()
    assert source.calls == ["a", "b", "c"]


def test_a_new_submit_replaces_what_is_still_queued():
    source = RecordingSource()
    prefetcher = Prefetcher(source, start=False)
    prefetcher.submit(["a", "b"])
    prefetcher.submit(["c", "a"])  # the annotator moved on: only the newest list matters
    prefetcher.run_pending()
    assert source.calls == ["c", "a"]


def test_a_failed_download_does_not_stop_the_rest():
    source = RecordingSource(fail={"b"})
    prefetcher = Prefetcher(source, start=False)
    prefetcher.submit(["a", "b", "c"])
    prefetcher.run_pending()
    assert source.calls == ["a", "b", "c"]


def test_submit_caps_the_list():
    source = RecordingSource()
    prefetcher = Prefetcher(source, start=False, limit=2)
    prefetcher.submit(["a", "b", "c"])
    prefetcher.run_pending()
    assert source.calls == ["a", "b"]


def test_background_worker_runs_submissions():
    source = RecordingSource()
    prefetcher = Prefetcher(source)
    prefetcher.submit(["x"])
    assert prefetcher.wait_idle(timeout=5)
    assert source.calls == ["x"]


class FakePrefetcher:
    def __init__(self):
        self.submitted = []

    def submit(self, refs):
        self.submitted.append(list(refs))


def _client(tmp_path, dataset, prefetcher):
    index = IndexDb(tmp_path / "index.sqlite")
    build_local_index(dataset, index)
    app = create_app(index=index, store=LocalDirStore(tmp_path / "ann"), tokens={ANA: "ana"},
                     prefetcher=prefetcher)
    return app.test_client(), index


def test_prefetch_api_queues_known_clips(tmp_path, dataset):
    fake = FakePrefetcher()
    client, index = _client(tmp_path, dataset, fake)
    ids = [c.clip_id for c in index.clips()]
    reply = client.post("/api/prefetch", json={"clip_ids": ids + ["nope__01", "../x"]},
                        headers=as_(ANA))
    assert reply.status_code == 202
    assert reply.get_json() == {"queued": len(ids)}
    assert fake.submitted == [[c.video_ref for c in index.clips()]]


def test_prefetch_api_needs_sign_in_and_a_list(tmp_path, dataset):
    fake = FakePrefetcher()
    client, _ = _client(tmp_path, dataset, fake)
    assert client.post("/api/prefetch", json={"clip_ids": []}).status_code == 401
    assert client.post("/api/prefetch", json={"clip_ids": "x"}, headers=as_(ANA)).status_code == 400
    assert client.post("/api/prefetch", json=[], headers=as_(ANA)).status_code == 400
    assert fake.submitted == []


def test_prefetch_api_is_a_no_op_without_a_prefetcher(tmp_path, dataset):
    client, index = _client(tmp_path, dataset, None)
    ids = [c.clip_id for c in index.clips()]
    reply = client.post("/api/prefetch", json={"clip_ids": ids}, headers=as_(ANA))
    assert reply.status_code == 202 and reply.get_json() == {"queued": 0}
