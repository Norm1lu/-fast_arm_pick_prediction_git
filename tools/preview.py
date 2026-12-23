"""A self-contained HTML plot. The raster and point share pixel-centre coordinates."""
from base64 import b64encode
from html import escape

import cv2
from fast_arm_stem_learning.spatial_data import unpack_spatial


def plot(sample, point):
    inputs = unpack_spatial(sample)
    if inputs is None:
        return '<div class="photo">样本未通过校验</div>'
    rgb, *_, roi = inputs
    height, width = rgb.shape[:2]
    pixels = rgb if sample.get('rgb_encoding') == 'bgr8' else rgb[:, :, ::-1]
    ok, image = cv2.imencode('.png', pixels)
    if not ok:
        raise ValueError('无法编码预览')
    marker = ''
    if point:
        u, v = point['projection_pixel']
        x, y = u - roi[0] + .5, v - roi[1] + .5
        if 0 <= x < width and 0 <= y < height:
            marker = f'''<g transform="translate({x} {y}) scale({height / 230})" fill="none">
            <circle r="9" stroke="#091d2d" stroke-width="4"/>
            <circle r="9" stroke="#fff" stroke-width="2"/>
            <circle r="3" fill="#00ffdf" stroke="#091d2d" stroke-width="1.5"/></g>'''
        else:
            marker = '<title>投影超出裁剪范围</title>'
    uri = b64encode(image).decode('ascii')
    return f'''<div class="photo"><svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}"
        role="img" aria-label="原始 RGB 局部画面与采摘点投影">
        <image width="{width}" height="{height}" href="data:image/png;base64,{uri}"/>{marker}</svg></div>'''


def card(row, sample):
    point = row['prediction']
    branch = '果组' if row['branch'] == 'group' else '单果'
    tag = {'estimate': '候选点', 'rejected': '拒绝预测', 'review_only': '需复核'}[row['status']]
    if point:
        coords = ' / '.join(f'{v * 1000:.2f}' for v in point['point_camera_m'])
        pixels = ' / '.join(f'{v:.2f}' for v in point['projection_pixel'])
        info = f'<small>X / Y / Z · mm</small><b>{coords}</b><small>原图 u / v · px</small><b>{pixels}</b>'
    else:
        reason = row['diagnostics'].get('scene_rejection', '无有效候选')
        label = '果实前方有遮挡' if reason == 'foreground_at_fruit' else '无有效候选'
        info = f'<small>拒绝原因</small><b>{label}</b><small>诊断</small><b>{escape(reason)}</b>'
    return f'''<article class="{row['status']}"><header>相机 {row['arm']} · {branch}<span>{tag}</span></header>
       {plot(sample, point)}<section>{info}</section>
       <details><summary>样本编号</summary>{escape(row['sample_id'])}</details></article>'''


def write_preview(path, rows, samples):
    cards = ''.join(card(row, sample) for row, sample in zip(rows, samples, strict=True))
    page = '''<!doctype html><html lang="zh-CN"><meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src data:; style-src 'unsafe-inline'">
    <title>草莓采摘点预测 · 离线回放</title>
    <style>
    *{box-sizing:border-box}body{margin:0 auto;padding:3% 4%;max-width:1540px;color:#172f39;
      font:16px/1.55 system-ui,sans-serif;background:#f4f6f4}h1{font-size:clamp(24px,3vw,36px);margin:0}
    p,details,small{color:#53666b}p{margin:8px 0 24px}main{display:grid;gap:16px;
      grid-template-columns:repeat(auto-fit,minmax(min(100%,234px),1fr))}
    article{background:white;border:1px solid #d9e1de;border-radius:13px;overflow:hidden;min-width:0}
    header,section,details{padding:14px 16px}header{font-weight:650;display:flex;justify-content:space-between}
    span{font-size:13px;color:#086755;background:#e0f4ed;padding:2px 8px;border-radius:6px}
    .rejected span,.review_only span{color:#98420d;background:#fff0dd}
    .photo{height:264px;background:#102125;display:grid;place-items:center;color:#fff}
    svg{display:block;width:100%;height:264px}small,b{display:block;font-variant-numeric:tabular-nums}
    b{font-size:14px}b+small{margin-top:10px}details{border-top:1px solid #ecf0ee;
      font:13px/1.5 system-ui,sans-serif;overflow-wrap:anywhere}summary{cursor:pointer}
    footer{margin:22px 0;font-size:14px;color:#45595c}
    </style><body><h1>草莓采摘点预测</h1>
    <p>圆心标出候选点在相机画面中的投影。局部画面已放大，像素坐标以原图左上角为起点。</p><main>'''
    page += cards + '''</main><footer>各相机使用各自的光学坐标系。预测值仅供离线核对，未授权机械臂运动。</footer></body></html>'''
    with path.open('x', encoding='utf-8') as f:
        f.write(page)
