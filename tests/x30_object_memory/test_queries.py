import base64
import copy
import http.client
import io
import json
import threading
from types import SimpleNamespace
import cv2
import numpy as np
from PIL import Image
import pytest
from conftest import observation
from x30_object_memory.service import make_http_server


def request(**kw):
    return dict(request_id='q1',map_id='lab',map_epoch='epoch1',text='red chair',second_look=True,**kw)


class FakeClient:
    """In-memory .chat mock; no networking, model, weights or GPU."""
    def __init__(self, transform=lambda answer,context:answer):
        self.calls=[]
        self.transform=transform

    def chat(self,messages,**options):
        self.calls.append((messages,options))
        context=json.loads(messages[-1]['content'][-1]['text'])
        evidence=context['evidence']
        oid=context['candidates'][0]['id']
        refs=[e['id'] for e in evidence if oid in {o['id'] for o in e['objects']}][:1]
        answer=dict(status='resolved',candidate_ids=[oid],descriptions=[
            dict(id=oid,caption='a red chair',colour='red',evidence_ids=refs)],relationships=[])
        answer=self.transform(answer,context)
        return SimpleNamespace(content=answer if isinstance(answer,str) else json.dumps(answer))


def confirmed(factory,client):
    memory=factory(query_client=client,model_version='fake-v1')
    for seq in range(4):
        def sharp(m,p):
            if seq==3:
                rng=np.random.default_rng(4)
                image=rng.integers(0,256,(100,100,3),dtype=np.uint8)
                p[0]=cv2.imencode('.jpg',image)[1].tobytes()
        memory.accept(observation(seq,mutate=sharp).wire)
    return memory


def test_summary_has_zero_images_and_no_model_call(factory):
    client=FakeClient();memory=confirmed(factory,client)
    q=request();q['second_look']=False
    result=memory.query(q)
    assert result['method']=='heuristic' and result['evidence']==[] and client.calls==[]
    assert result['candidates'][0]['position'][2]==2


def test_grounded_second_look_persists_and_cache_contains_no_images(factory):
    client=FakeClient();memory=confirmed(factory,client)
    before=memory.objects()['objects'][0]
    result=memory.query(request())
    assert result['status']=='resolved' and result['method']=='vlm'
    assert result['selected_ids']==[1]
    after=memory.objects()['objects'][0]
    assert after['caption']=='a red chair' and after['semantic_revision']==1
    assert after['position']==before['position'] and after['geometry_revision']==before['geometry_revision']
    assert factory().objects()['objects'][0]['caption']=='a red chair'
    assert memory.query(dict(request(),request_id='q2'))['cached']
    assert len(client.calls)==1
    assert 'image_url' not in json.dumps(memory.annotator.cache)
    messages,opts=client.calls[0]
    assert len(messages)==2 and opts['timeout_s']<=8
    output_format=opts['extra']['response_format']
    assert output_format['type']=='json_schema'
    assert output_format['json_schema']['schema']['additionalProperties'] is False
    assert output_format['json_schema']['schema']['properties']['relationships']['maxItems']==0
    images=[p for p in messages[-1]['content'] if p['type']=='image_url']
    assert 1<=len(images)<=2
    for part in images:
        data=base64.b64decode(part['image_url']['url'].split(',')[1])
        assert max(Image.open(io.BytesIO(data)).size)<=512


@pytest.mark.parametrize('mutate',[
    lambda a,c:dict(a,candidate_ids=[9999]),
    lambda a,c:dict(a,position=[999,999,0]),
    lambda a,c:dict(a,descriptions=[dict(a['descriptions'][0],evidence_ids=['unknown'])]),
    lambda a,c:dict(a,descriptions=[dict(a['descriptions'][0],position=[999,0,0])]),
    lambda a,c:dict(a,relationships=[dict(subject_id=1,object_id=2,predicate='near',evidence_ids=[])]),
    lambda a,c:'not JSON',
])
def test_bad_model_output_falls_back_without_mutation(factory,mutate):
    memory=confirmed(factory,FakeClient(mutate))
    before=memory.objects()
    result=memory.query(request())
    assert result['method']=='heuristic' and result['status']=='ambiguous'
    assert memory.objects()==before


def test_timeout_missing_images_and_disabled_model_leave_map_usable(factory):
    class Timeout:
        def chat(self,*a,**kw):
            raise TimeoutError('mock deadline')
    memory=confirmed(factory,Timeout())
    result=memory.query(request())
    assert result['model_status']=='TimeoutError'
    assert memory.annotator.budget.total_calls==1
    for directory in ('crops','frames'):
        for p in (memory.store.root/directory).glob('*.jpg'):
            p.unlink()
    result=memory.query(request())
    assert result['model_status']=='missing_evidence'
    assert memory.objects()['objects'][0]['position'][2]==2
    assert factory().query(request())['model_status']=='missing_evidence'


def test_old_evidence_cannot_resolve_changed_geometry_without_current_crop(factory):
    client=FakeClient();memory=factory(query_client=client)
    for seq in range(4):
        def move(m,p):
            m['T_map_camera']['matrix'][3]=seq*.04
        memory.accept(observation(seq,mutate=move).wire)
        if seq==0:old_views=copy.deepcopy(memory.store.state['objects'][0]['views'])
    # Simulate a retained historical view when no usable current crop exists.
    memory.store.state['objects'][0]['views']=old_views
    result=memory.query(request())
    assert result['status']=='ambiguous'
    assert result['descriptions'][0]['historical']
    assert memory.objects()['objects'][0]['semantic_geometry_revision']==0


def test_changed_state_during_inference_discards_answer(factory):
    memory=None
    def change(answer,context):
        memory.accept(observation(4).wire)
        return answer
    client=FakeClient(change);memory=confirmed(factory,client)
    result=memory.query(request())
    assert result['status']=='stale' and result['model_status']=='state_changed'
    assert memory.objects()['objects'][0]['semantic_revision']==0


def test_expired_during_inference_discards_answer(factory):
    now=[5_000_000_000]
    def expire(answer,context):
        now[0]=30_000_000_000
        return answer
    memory=factory(query_client=FakeClient(expire),clock=lambda:now[0])
    memory.accept(observation().wire)
    assert memory.query(request())['status']=='stale'
    assert memory.objects()['objects'][0]['semantic_revision']==0


def test_semantic_correction_keeps_previous_claim_and_native_label(factory):
    client=FakeClient();memory=confirmed(factory,client)
    memory.query(request())
    def correction(answer,context):
        answer['descriptions'][0].update(caption='a blue stool',colour='blue',label_matches=False)
        return answer
    memory.annotator.client=FakeClient(correction)
    memory.annotator.model_version='fake-v2'
    result=memory.query(request())
    row=memory.objects()['objects'][0]
    assert row['caption']=='a blue stool' and row['label']=='chair'
    assert row['semantic_revision']==2 and len(row['semantic_history'])==2
    assert row['semantic_history'][0]['claim']['caption']=='a red chair'
    assert result['status']=='ambiguous'


def test_new_geometry_invalidates_cache_and_expected_revision(factory):
    client=FakeClient();memory=confirmed(factory,client)
    memory.query(request())
    old_revision=memory.objects()['objects'][0]['geometry_revision']
    def move(m,p):m['T_map_camera']['matrix'][3]=.1
    memory.accept(observation(4,mutate=move).wire)
    result=memory.query(request(expected_revisions={'1':old_revision}))
    assert result['status']=='stale' and len(client.calls)==1
    result=memory.query(request())
    assert len(client.calls)==2 and not result.get('cached')


def test_query_epoch_ids_and_deadline_validation(factory):
    memory=confirmed(factory,FakeClient())
    for changes in ({'map_epoch':'old'},{'object_ids':[999]},{'timeout_s':100}):
        q=request();q.update(changes)
        with pytest.raises(ValueError):
            memory.query(q)


def test_local_query_http_is_authenticated_and_model_free(factory):
    memory=factory();memory.accept(observation().wire)
    server=make_http_server(memory,'cpu-query-test-token')
    thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
    try:
        conn=http.client.HTTPConnection('127.0.0.1',server.server_port,timeout=3)
        q=request();q['second_look']=False
        conn.request('POST','/v1/queries',json.dumps(q),{'Authorization':'Bearer cpu-query-test-token'})
        response=conn.getresponse();result=json.loads(response.read());conn.close()
        assert response.status==200 and result['evidence']==[] and result['method']=='heuristic'
        conn=http.client.HTTPConnection('127.0.0.1',server.server_port,timeout=3)
        conn.request('POST','/v1/queries',json.dumps(q))
        response=conn.getresponse();assert response.status==401;response.read();conn.close()
    finally:
        server.shutdown();server.server_close();thread.join(3)


def test_large_scene_and_crop_share_two_image_resolution_budget(factory):
    def wide_detector(image):
        h,w=image.shape[:2];mask=np.zeros((h,w),bool)
        mask[int(h*.3):int(h*.7),int(w*.3):int(w*.7)]=True
        return [dict(label='chair',score=.9,mask=mask)]
    def wide(m,p):
        h,w=1000,1600
        image=np.zeros((h,w,3),np.uint8);image[::4]=255
        p[0]=cv2.imencode('.jpg',image)[1].tobytes()
        m['calibration'].update(width=w,height=h,K=[1280.,0,800,0,800.,500,0,0,1])
        m['rgb'].update(width=w,height=h)
    client=FakeClient();memory=factory(detect=wide_detector,query_client=client)
    memory.accept(observation(mutate=wide).wire)
    memory.query(request())
    images=[p for p in client.calls[0][0][-1]['content'] if p['type']=='image_url']
    sizes=[Image.open(io.BytesIO(base64.b64decode(p['image_url']['url'].split(',')[1]))).size for p in images]
    assert len(images)==2 and max(max(size) for size in sizes)==512
    assert all(max(size)<=512 for size in sizes)


def test_grounded_semantic_relationship_is_separate_from_geometry(factory):
    def two_objects(image):
        left=np.zeros(image.shape[:2],bool);right=left.copy()
        left[30:70,20:45]=True;right[30:70,55:80]=True
        return [dict(label='chair',score=.9,mask=left),dict(label='table',score=.9,mask=right)]
    def relationship(answer,context):
        refs=[e['id'] for e in context['evidence'] if {1,2} <= {o['id'] for o in e['objects']}]
        answer['relationships']=[dict(subject_id=1,object_id=2,predicate='used_with',evidence_ids=refs)]
        return answer
    now=[7_000_000_000]
    memory=factory(detect=two_objects,query_client=FakeClient(relationship),clock=lambda:now[0])
    for seq in (0,1,2,6):
        def sharp(m,p):
            if seq==6:
                p[0]=cv2.imencode('.jpg',np.random.default_rng(6).integers(0,256,(100,100,3),dtype=np.uint8))[1].tobytes()
        memory.accept(observation(seq,mutate=sharp).wire)
    before=[o['position'] for o in memory.objects()['objects']]
    result=memory.query(request(object_ids=[1,2]))
    assert result['method']=='vlm' and result['relationships'][0]['predicate']=='used_with'
    assert result['geometric_relationships'][0]['predicates']
    state=memory.objects()
    assert not state['semantic_relationships'][0]['historical']
    assert state['semantic_relationships'][0]['supporting_evidence']
    now[0]=8_000_000_000
    def move(m,p):m['T_map_camera']['matrix'][3]=.1
    memory.accept(observation(7,mutate=move).wire)
    assert memory.objects()['semantic_relationships'][0]['historical']
    assert any(o['ambiguous'] for o in memory.objects()['objects'])


def test_query_history_bound_and_full_capture_provenance(factory):
    memory=confirmed(factory,FakeClient())
    for i in range(10):
        memory.annotator.model_version=f'fake-v{i}'
        memory.query(request())
    row=memory.objects()['objects'][0]
    assert row['semantic_revision']==10 and len(row['semantic_history'])==8
    evidence=row['semantic_history'][-1]['supporting_evidence'][0]
    assert evidence['blob'] and evidence['stamp_ns'] and evidence['objects']


def test_http_upload_advances_while_mock_query_waits_and_rejects_stale_answer(factory):
    from x30_object_memory.upload import Uploader
    entered,release=threading.Event(),threading.Event()
    def wait(answer,context):
        entered.set()
        if not release.wait(3):
            raise TimeoutError('test release deadline')
        return answer
    memory=confirmed(factory,FakeClient(wait))
    server=make_http_server(memory,'cpu-overlap-test-token')
    server_thread=threading.Thread(target=server.serve_forever,daemon=True);server_thread.start()
    results=[]
    def query():
        connection=http.client.HTTPConnection('127.0.0.1',server.server_port,timeout=5)
        connection.request('POST','/v1/queries',json.dumps(request()),{'Authorization':'Bearer cpu-overlap-test-token'})
        response=connection.getresponse();results.append(json.loads(response.read()));connection.close()
    query_thread=threading.Thread(target=query);query_thread.start()
    try:
        assert entered.wait(2)
        uploader=Uploader(f'http://127.0.0.1:{server.server_port}','cpu-overlap-test-token')
        assert uploader(observation(4))['processing_status']=='applied'
        release.set();query_thread.join(3)
        assert results[0]['status']=='stale' and results[0]['model_status']=='state_changed'
        assert memory.objects()['objects'][0]['semantic_revision']==0
    finally:
        release.set();query_thread.join(3)
        server.shutdown();server.server_close();server_thread.join(3)


def test_explicit_historical_recheck_can_describe_old_images_without_current_claims(factory):
    now=[5_000_000_000]
    client=FakeClient();memory=factory(query_client=client,clock=lambda:now[0])
    memory.accept(observation().wire)
    now[0]=30_000_000_000
    assert memory.query(request())['status']=='stale' and not client.calls
    result=memory.query(request(allow_historical=True))
    assert result['method']=='vlm' and result['status']=='ambiguous' and result['historical']
    assert result['descriptions'][0]['historical']
    assert memory.objects()['objects'][0]['semantic_status']=='historical'


def test_clock_rewind_does_not_treat_future_evidence_as_current(factory):
    now=[5_000_000_000]
    client=FakeClient();memory=factory(query_client=client,clock=lambda:now[0])
    memory.accept(observation().wire)
    now[0]=500_000_000
    assert memory.objects()['result_status']=='stale'
    assert memory.query(request())['status']=='stale' and not client.calls
    result=memory.query(request(allow_historical=True))
    assert result['status']=='ambiguous' and result['historical']
    assert result['descriptions'][0]['historical']


def test_interrupted_http_upload_cannot_publish_partial_state(factory):
    import socket
    memory=factory();server=make_http_server(memory,'cpu-partial-upload-token')
    worker=threading.Thread(target=server.serve_forever,daemon=True);worker.start()
    try:
        bundle=observation()
        connection=http.client.HTTPConnection('127.0.0.1',server.server_port,timeout=3)
        connection.request('PUT','/v1/observations/'+bundle.observation_id,bundle.wire[:-1],
                           {'Content-Length':str(len(bundle.wire)),'Authorization':'Bearer cpu-partial-upload-token'})
        connection.sock.shutdown(socket.SHUT_WR)
        response=connection.getresponse();response.read();connection.close()
        assert response.status==422 and memory.objects()['revision']==0
    finally:
        server.shutdown();server.server_close();worker.join(3)


def test_call_budget_includes_failures_but_cache_hits_are_free(factory):
    client=FakeClient();memory=confirmed(factory,client)
    memory.annotator.budget.cfg.max_calls_total=1
    memory.query(request())
    assert memory.query(request())['cached']
    memory.annotator.model_version='new-version'
    assert memory.query(request())['model_status']=='call budget exhausted'
    assert len(client.calls)==1 and memory.annotator.budget.total_completion_tokens==500


def test_one_changed_object_does_not_invalidate_other_object_in_same_scene():
    from x30_semantic_map.annotator import Annotator
    evidence=[dict(id='scene',historical=False,historical_object_ids=[2],objects=[
        dict(id=1,geometry_revision=1),dict(id=2,geometry_revision=1)])]
    def answer(oid):
        return dict(status='resolved',candidate_ids=[oid],descriptions=[
            dict(id=oid,caption='visible object',evidence_ids=['scene'])],relationships=[])
    assert not Annotator._validate(answer(1),{1,2},evidence)['descriptions'][0]['historical']
    assert Annotator._validate(answer(2),{1,2},evidence)['descriptions'][0]['historical']


def test_evidence_age_invalidates_cache_before_latest_observation_expires(factory):
    now=[5_000_000_000];client=FakeClient()
    memory=factory(query_client=client,clock=lambda:now[0])
    for seq in range(4):memory.accept(observation(seq).wire)
    assert memory.query(request())['status']=='resolved'
    now[0]=12_000_000_000  # State expires at 14s, retained captures were at 1s.
    result=memory.query(request())
    assert not result.get('cached') and len(client.calls)==2
    assert result['status']=='ambiguous' and result['descriptions'][0]['historical']


def test_appearance_change_refreshes_crop_without_changing_geometry(factory):
    memory=factory(query_client=FakeClient())
    memory.accept(observation().wire)
    before=memory.objects()['objects'][0]
    def blue(m,p):
        image=cv2.imdecode(np.frombuffer(p[0],np.uint8),cv2.IMREAD_COLOR)
        image[30:70,30:70]=[220,30,20]
        p[0]=cv2.imencode('.jpg',image)[1].tobytes()
    memory.accept(observation(1,mutate=blue).wire)
    after=memory.objects()['objects'][0]
    assert after['geometry_revision']==before['geometry_revision']
    assert after['visual_revision']>before['visual_revision']
    assert after['views'][0]['observation_id']=='robot/session/1'


def test_geometry_update_keeps_current_crop_even_with_unchanged_appearance(factory):
    memory=factory(query_client=FakeClient())
    for seq in range(4):memory.accept(observation(seq).wire)
    before=memory.objects()['objects'][0]
    def shift(m,p):m['T_map_camera']['matrix'][3]=.01
    memory.accept(observation(4,mutate=shift).wire)
    after=memory.objects()['objects'][0]
    assert after['geometry_revision']>before['geometry_revision']
    assert after['visual_revision']==before['visual_revision']
    assert len(after['views'])<=3
    assert after['views'][0]['evidence']['geometry_revision']==after['geometry_revision']
    assert not memory.query(request())['descriptions'][0]['historical']
