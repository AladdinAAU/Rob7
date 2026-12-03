import json
import threading
import pytest
from conftest import observation
from x30_object_memory.contract import pack
from x30_object_memory.service import make_http_server
from x30_object_memory.upload import Spool, Uploader


def test_lost_ack_retry_after_restart_applies_once(factory,tmp_path):
    spool=Spool(tmp_path/'spool')
    session,seq=spool.reserve()
    b=observation(seq,session=session)
    spool.enqueue(b.manifest,b.parts)
    memory=factory()
    def lose_reply(bundle):
        memory.accept(bundle.wire)
        raise TimeoutError('lost ACK')
    with pytest.raises(TimeoutError):
        spool.send_one(lose_reply,5_000_000_000)
    assert len(spool._files())==1
    spool=Spool(tmp_path/'spool')
    memory=factory()
    assert spool.send_one(lambda b: memory.accept(b.wire),5_000_000_000)['status']=='duplicate'
    assert len(spool._files())==0 and memory.objects()['revision']==1


def test_out_of_order_digest_conflict_and_bounded_recent_receipts(factory):
    memory=factory(clock=lambda:2_000_000_000)
    memory.accept(observation(2,stamp_ns=1_000_000_002).wire)
    with pytest.raises(ValueError,match='stale'):
        memory.accept(observation(1,stamp_ns=1_000_000_001).wire)
    changed=observation(2,stamp_ns=1_000_000_002,points=False)
    with pytest.raises(ValueError,match='conflicts'):
        memory.accept(changed.wire)
    assert memory.objects()['revision']==1


@pytest.mark.parametrize('stage',['blobs','snapshot','before_pointer','after_pointer'])
def test_interrupted_publication_does_not_duplicate_or_reset(factory,stage):
    memory=factory()
    memory.accept(observation(0).wire)
    before=memory.objects()
    def fail(where):
        if where==stage:
            raise OSError('injected disk/crash failure')
    broken=factory(fault=fail)
    with pytest.raises(OSError):
        broken.accept(observation(1).wire)
    with pytest.raises(RuntimeError):
        broken.accept(observation(1).wire)
    reopened=factory()
    revision=reopened.objects()['revision']
    if stage=='after_pointer':
        assert revision==2
        assert reopened.accept(observation(1).wire)['status']=='duplicate'
    else:
        assert reopened.objects()==before
        assert reopened.accept(observation(1).wire)['status']=='accepted'
    assert reopened.objects()['revision']==2


def test_corrupt_snapshot_fails_closed_and_missing_crop_is_explicit(factory):
    memory=factory()
    memory.accept(observation().wire)
    row=memory.objects()['objects'][0]
    crop=memory.store.root/'crops'/(row['views'][0]['blob']+'.jpg')
    crop.write_bytes(b'corrupt')
    assert memory.objects()['objects'][0]['views'][0]['available'] is False
    assert factory().objects()['objects'][0]['views'][0]['available'] is False
    snapshot=memory.store.root/'snapshots'/(memory.store.pointer['current']+'.json')
    snapshot.write_text('{}')
    with pytest.raises(ValueError,match='corrupt'):
        factory()


def test_disk_quota_rejects_before_publication(factory):
    memory=factory(quota_bytes=100)
    with pytest.raises(ValueError,match='quota'):
        memory.accept(observation().wire)
    assert not memory.store.current.exists()
    assert memory.store.usage()<100  # only the ownership marker


def test_spool_drop_bound_expiry_and_bad_receipt(tmp_path):
    spool=Spool(tmp_path/'spool',max_bytes=50000,max_bundles=2)
    for i in range(10):
        session,seq=spool.reserve()
        b=observation(seq,session=session)
        spool.enqueue(b.manifest,b.parts)
        assert len(spool._files())<=2 and spool.usage()<=50000
    assert spool.state['dropped']==8
    with pytest.raises(ValueError,match='receipt'):
        spool.send_one(lambda b:{'status':'accepted'},11_000_000_000)
    assert len(spool._files())==2
    spool.send_one(lambda b:pytest.fail('expired input must not upload'),100_000_000_000)
    assert len(spool._files())==1
    assert Spool(tmp_path/'spool').reserve()[1]==10


def test_inflight_upload_cannot_be_evicted(tmp_path):
    spool=Spool(tmp_path/'spool',max_bundles=1)
    session,seq=spool.reserve()
    b=observation(seq,session=session)
    spool.enqueue(b.manifest,b.parts)
    entered,release=threading.Event(),threading.Event()
    errors=[]
    def send(bundle):
        entered.set(); release.wait(3)
        raise TimeoutError()
    def worker():
        try: spool.send_one(send,5_000_000_000)
        except TimeoutError: errors.append('expected')
    thread=threading.Thread(target=worker)
    thread.start()
    try:
        assert entered.wait(2)
        session,seq=spool.reserve()
        next_bundle=observation(seq,session=session)
        with pytest.raises(BlockingIOError):
            spool.enqueue(next_bundle.manifest,next_bundle.parts)
    finally:
        release.set();thread.join(3)
    assert errors==['expected'] and len(spool._files())==1


def test_actual_loopback_mock_transport(factory,tmp_path):
    memory=factory()
    server=make_http_server(memory,'local-test-token-123')
    thread=threading.Thread(target=server.serve_forever,daemon=True)
    thread.start()
    try:
        uploader=Uploader(f'http://127.0.0.1:{server.server_port}','local-test-token-123')
        spool=Spool(tmp_path/'spool')
        session,seq=spool.reserve()
        b=observation(seq,session=session)
        spool.enqueue(b.manifest,b.parts)
        assert spool.send_one(uploader,5_000_000_000)['processing_status']=='applied'
        assert len(spool._files())==0
        assert memory.objects()['objects'][0]['position'][2]==2
    finally:
        server.shutdown();server.server_close();thread.join(3)


@pytest.mark.parametrize('url',['http://example.com','https://user:secret@example.com',
                              'https://example.com/path','file:///tmp/a'])
def test_uploader_rejects_unsafe_configuration(url):
    with pytest.raises(ValueError):
        Uploader(url,'local-test-token-123')


def test_long_sequence_bounds_snapshots_receipts_and_older_retries(factory):
    memory=factory(clock=lambda:2_000_000_000)
    first=None
    for seq in range(140):
        b=observation(seq,stamp_ns=1_000_000_000+seq*1_000_000)
        first=first or b
        memory.accept(b.wire)
        assert len(list((memory.store.root/'snapshots').glob('*.json')))<=2
        assert memory.store.usage()<=memory.store.quota
    state=memory.objects()
    assert len(state['receipts'])==128 and len(state['objects'])==1
    assert len(state['objects'][0]['hist'])<=40
    assert len(list((memory.store.root/'crops').glob('*.jpg')))<=6
    with pytest.raises(ValueError,match='stale'):
        factory(clock=lambda:2_000_000_000).accept(first.wire)


def test_unowned_directory_is_never_cleaned(tmp_path,factory):
    from x30_object_memory.store import Store
    path=tmp_path/'historical';path.mkdir()
    data=path/'history.json';data.write_text('preserve')
    with pytest.raises(ValueError,match='unowned'):
        Store(path)
    with pytest.raises(ValueError,match='unowned'):
        Spool(path)
    assert data.read_text()=='preserve'
