from pathlib import Path
import base64
import json
import numpy as np
D=Path(__file__).resolve().parent
keys='raw_t emg t target_deg b_deg cnn_deg b_drives cnn_drives'.split()
with np.load(D/'thumb_event_data.npz',allow_pickle=False) as z:
    assert list(z['joints'].astype(str))==['THUMB_CMC_FE','THUMB_CMC_AA','THUMB_MCP_FE','THUMB_IP_FE']
    assert np.all(np.diff(z['raw_t'])>0) and np.all(np.diff(z['t'])>0)
    data={k: base64.b64encode(np.asarray(z[k],dtype='<f8').tobytes()).decode() for k in keys}
    for k in keys: np.testing.assert_array_equal(np.frombuffer(base64.b64decode(data[k]),dtype='<f8'),z[k].ravel())
page=(D/'thumb_event_template.html').read_text().replace('__PACKED_RECORDS__',json.dumps(data,separators=(',',':')))
(D/'thumb_event.html').write_text(page)
link='<p><a href="thumb_event.html">查看拇指约 0.50 秒伸展 · 同步 EMG、40 路控制量与关节角</a></p>'
for name in ['viewer_template.html','model_explorer.html']:
    p=D/name
    original=p.read_text()
    if link not in original:
        assert '</h1>' in original
        p.write_text(original.replace('</h1>','</h1>'+link,1))
