import json
from types import SimpleNamespace
import cv2
import numpy as np
import pytest
import torch
from czur_doc.geometry import expanded_uv, rectify_heads, repair_mask, project_grid
from czur_doc.routing import select_modes, CLASS_TO_MODE, LABELS


def identity(h,w):
    y,x=np.mgrid[:h,:w]
    return np.stack(((x+.5)*2/w-1,(y+.5)*2/h-1),-1).astype(np.float32)


@pytest.mark.parametrize('index',range(7))
def test_requested_class_routing(index):
    p=np.eye(7)[index]
    modes,report=select_modes(['auto'],p)
    assert modes==[CLASS_TO_MODE[index]] and report['label']==LABELS[index]
    assert select_modes(['photo'],p)[0]==['photo']
    assert select_modes(['none'],p)[0]==[]
    assert select_modes(['auto',CLASS_TO_MODE[index]],p)[0]==modes


def test_none_must_be_alone_and_scores_are_softmax():
    with pytest.raises(ValueError):select_modes(['none','auto'],np.eye(7)[0])
    with pytest.raises(ValueError):select_modes(['auto'],np.ones(7))


def test_displacement_upsampling_preserves_identity_and_extrapolation():
    uv=identity(4,6)
    np.testing.assert_allclose(expanded_uv(uv,(13,23)),identity(13,23),atol=2e-7)
    uv[...,0]-=2
    grid=expanded_uv(uv,(13,23))
    assert grid[...,0].min() < -1
    np.testing.assert_allclose(grid[...,0],identity(13,23)[...,0]-2,atol=5e-7)


def test_outside_quad_samples_original_outside_source_uses_shadow():
    source=np.full((12,12,3),.8,np.float32)
    source[:,:,0]=np.arange(12)[None]/12
    shadow=np.full((512,512,3),.6,np.float32)
    finger=np.ones((512,512),np.float32)
    uv=identity(8,8);uv[...,0]-=.5
    inverse=np.array([[1,0,3],[0,1,2],[0,0,1]])
    result=rectify_heads(source,uv,shadow,finger,(8,8),(8,8),inverse,blur=False,fill='shadow')
    assert result['xy'][0,0,0]==pytest.approx(1)
    assert not result['outside'].any()  # x=1 is outside crop, inside full source
    assert result['filled'][0,0,0]==pytest.approx(1/12)
    assert result['finger_warped'][:,0].max()==0  # head outside crop gets black
    np.testing.assert_allclose(result['shadow_warped'],.6)
    uv[...,0]-=1
    result=rectify_heads(source,uv,shadow,finger,(8,8),(8,8),inverse,blur=False,fill='shadow')
    assert result['outside'].any()
    np.testing.assert_allclose(result['filled'][result['outside']],.6)
    np.testing.assert_allclose(result['deshadow'][result['outside']],1)


def test_repair_mask_uses_only_enabled_finger_and_explicit_external():
    finger=np.full((2,2),.7,np.float32)
    external=np.array([[.2,.5],[0,1]],np.float32)
    np.testing.assert_array_equal(repair_mask(finger),np.zeros((2,2),np.float32))
    np.testing.assert_array_equal(repair_mask(finger,True),finger)
    np.testing.assert_array_equal(repair_mask(finger,external=external),external)
    np.testing.assert_allclose(repair_mask(finger,True,external),[[.9,1],[.7,1]])
    with pytest.raises(ValueError):repair_mask(finger,external=np.zeros((3,3)))


@pytest.mark.parametrize('detect', [False, True, 'unreliable'])
def test_none_process_calls_four_head_stage1_once_and_never_stage2(tmp_path, detect):
    from czur_doc.runner import Models
    class FakeStage1:
        calls=0
        def __call__(self,rgb):
            self.calls+=1
            return dict(uv=torch.from_numpy(identity(128,128))[None],shadow=torch.ones(1,3,512,512)*.8,
                        finger=torch.ones(1,1,512,512)*.2,cls_scores=torch.tensor([[1.,0,0,0,0,0,0]]))
    m=Models.__new__(Models);m.device=torch.device('cpu');m.detector=None;m.dewarp=True
    if detect:
        m.detector=SimpleNamespace(predict=lambda **kwargs: [SimpleNamespace(boxes=None)])
    if detect == 'unreliable':
        m.detector=SimpleNamespace(predict=lambda **kwargs: [SimpleNamespace(
            boxes=torch.ones((1,6)),keypoints=None)])
    m.stage1=FakeStage1()
    m.cfg=dict(classification=dict(labels=list(LABELS)))
    def forbidden():raise AssertionError('Stage2 must not load for none')
    m.load_stage2=forbidden
    pixels=np.arange(65*97*3,dtype=np.uint8).reshape(65,97,3)
    p=tmp_path/'input.png';cv2.imwrite(str(p),pixels)
    out=tmp_path/'out';out.mkdir()
    args=SimpleNamespace(max_side=96,modes=['none'],mask=None,use_finger_mask=True,
                         on_no_document='keep' if detect == 'unreliable' else 'error')
    result=m.process(p,out,args)
    assert m.stage1.calls==1 and result['stage2_skipped']
    if detect:
        assert result['crop_status']=='no_detection_full_image'
        assert result['crop_confidence'] is None
        assert result['corners_xy']==[[0,0],[96,0],[96,64],[0,64]]
        assert result['crop_box_xyxy']==[0,0,96,64]
        assert result['crop_hw']==[65,97]
        np.testing.assert_array_equal(result['original_to_crop_homography'],np.eye(3))
        saved_crop=cv2.imread(str(out/'crop.jpg'))
        assert saved_crop.shape==pixels.shape
        assert np.abs(saved_crop.astype(float)-pixels).mean()<3
    assert (out/'final.jpg').read_bytes()==(out/'dewarp.jpg').read_bytes()
    for name in ('source_grid.jpg','detection.jpg','stage1_predictions.npz','index.html','overview.jpg','mask.png'):
        assert (out/name).exists()


def test_published_manifest_matches_routing():
    from pathlib import Path
    config=json.loads((Path(__file__).parents[2]/'config.json').read_text())
    assert config['schema']==3
    assert config['classification']['labels']==list(LABELS)
    assert config['classification']['class_to_mode']==list(CLASS_TO_MODE)
    assert set(config['weights'])=={'stage1','r1','crop'}


@pytest.mark.parametrize('fill', ['white', 'black', 'shadow', 'replicate'])
@pytest.mark.parametrize('repair', ['disabled', 'finger', 'external'])
def test_stage2_mask_excludes_automatic_oob_but_honors_explicit_repairs(tmp_path, fill, repair):
    from czur_doc.runner import Models
    from czur_doc.models.stage2 import compose

    uv = identity(128,128)
    uv[...,0] -= .8  # Force true source overflow in the rectified page.
    class FakeStage1:
        def __call__(self, rgb):
            return dict(uv=torch.from_numpy(uv)[None], shadow=torch.full((1,3,512,512),.5),
                        finger=torch.full((1,1,512,512),.4),
                        cls_scores=torch.tensor([[1.,0,0,0,0,0,0]]))
    captured = {}
    def stage2(inputs, ids):
        captured['input'] = inputs.detach().cpu().numpy()
        return dict(residual=torch.zeros((1,3,*inputs.shape[-2:])),base_alpha=torch.zeros(1,1,1,1))
    model = Models.__new__(Models)
    model.device = torch.device('cpu')
    model.detector = None
    model.dewarp = True
    model.stage1 = FakeStage1()
    model.cfg = dict(blur_uv=False,classification=dict(labels=list(LABELS)))
    model.r1 = stage2
    model.load_stage2 = lambda: None
    model.compose = compose
    source = np.full((16,24,3),102,np.uint8)
    path = tmp_path/'page.png'
    cv2.imwrite(str(path),source)
    external = None
    if repair == 'external':
        external = tmp_path/'external.png'
        mask = np.zeros((16,24),np.uint8)
        mask[:,:4] = 255  # Explicit repair remains valid inside OOB regions.
        cv2.imwrite(str(external),mask)
    out = tmp_path/'out'
    out.mkdir()
    args = SimpleNamespace(max_side=None,modes=['original'],mask=external,
                           use_finger_mask=repair=='finger',on_no_document='keep',
                           fill=fill,visualize=True)
    result = model.process(path,out,args)
    outside = cv2.imread(str(out/'out_of_source.png'),cv2.IMREAD_GRAYSCALE)>0
    assert outside.any() and (~outside).any()
    actual = captured['input'][0,3,:16,:24]
    if repair == 'disabled':
        np.testing.assert_array_equal(actual,np.zeros((16,24)))
        assert result['mask_nonzero_pixels'] == 0
    elif repair == 'finger':
        expected = cv2.imread(str(out/'finger_full.png'),cv2.IMREAD_GRAYSCALE)/255
        np.testing.assert_allclose(actual,expected,atol=1/255)
        assert actual[~outside].max() == pytest.approx(.4)
        assert actual[outside].max() < 1
    else:
        expected = cv2.imread(str(external),cv2.IMREAD_GRAYSCALE)/255
        np.testing.assert_array_equal(actual,expected)
        assert actual[outside].max() == 1
    expected_rgb = {'white':1.,'black':0.,'shadow':.5,'replicate':.4}[fill]
    # RGB fill reaches Stage2 independently of its fourth-channel repair mask.
    np.testing.assert_allclose(captured['input'][0,4:7,:16,:24][:,outside],expected_rgb)
    assert result['mask_source']['out_of_source'] == 'fill only; excluded from repair mask'
