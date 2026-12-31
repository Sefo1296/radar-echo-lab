"""Radar Echo Lab: run with `streamlit run app.py`."""
import math
import streamlit as st
import streamlit.components.v1 as components
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from radar_sim import (
    simulate, FS, BW, PRF, FC, RANGE_BIN_M, RESOLUTION_M,
    BLIND_SPEED_M_S, UNAMBIGUOUS_SPEED_M_S, LAMBDA,
)

st.set_page_config(page_title='RADAR / Echo Lab', page_icon='📡', layout='wide', initial_sidebar_state='expanded')

BG='#06101b'; PANEL='#0c1b29'; GRID='#193341'; BORDER='#284654'; CYAN='#5de2ca'; ORANGE='#ffab6a'; BLUE='#87aff2'; INK='#eaf6f5'; MUTED='#98afbb'
st.markdown('''<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500;600&family=Inter:wght@400;500;600;700;800&display=swap');
html,body,[class*="css"],section[data-testid="stSidebar"],div[data-testid="stAppViewContainer"]{font-family:Inter,Arial,sans-serif!important}
.stApp{background:radial-gradient(ellipse at 70% -25%, #12313e 0%,#06101b 46%);color:#eaf6f5}
section[data-testid="stSidebar"]{background:#0b1d2a;border-right:1px solid #294450}
section[data-testid="stSidebar"] .stMarkdown p{color:#a7bfcc}
.block-container{padding-top:1.15rem;padding-bottom:1.3rem;max-width:1550px}
[data-testid="stMetric"]{border:1px solid #294450;border-radius:12px;background:#0d2130;padding:12px 18px}
[data-testid="stMetricLabel"]{color:#98afbb!important}
[data-testid="stMetricValue"]{color:#eaf6f5!important;font-size:1.7rem!important}
[data-baseweb="tab-list"]{gap:.7rem}
button[data-baseweb="tab"]{color:#a7bdc9!important;border-radius:9px 9px 0 0}
button[aria-selected="true"]{color:#5de2ca!important}
.stSlider [data-baseweb="slider"] div[role="slider"]{background:#5de2ca}
div[data-testid="stAlert"]{background:#112531;border:1px solid #294450}
h1,h2,h3{letter-spacing:-.025em}
.kicker{color:#5de2ca;letter-spacing:2.2px;font-size:12px;font-weight:800}
.main-title{font-size:clamp(30px,3.7vw,54px);font-weight:800;line-height:1.08;margin:7px 0 5px}
.lead{color:#9cb5c1;font-size:15px;line-height:1.45;margin:0 0 17px}
.little-tag{display:inline-block;border:1px solid #32635f;background:#0c2b32;color:#5de2ca;font-size:11px;font-weight:700;letter-spacing:1px;border-radius:100px;padding:7px 11px}
.sec-title{margin:18px 0 8px;font-size:15px;font-weight:750;letter-spacing:.4px;color:#eaf6f5}
.small-note{font-size:12px;color:#97afbc;line-height:1.55}
.stCaption, [data-testid="stCaptionContainer"]{color:#91a7b8!important}
</style>''', unsafe_allow_html=True)

DEFAULTS={'clutter_pct':78,'speed':18.0,'target_range':2600,'apply_mti':True}
for k,v in DEFAULTS.items():
    if k not in st.session_state: st.session_state[k]=v
def reset_controls():
    for k,v in DEFAULTS.items(): st.session_state[k]=v

with st.sidebar:
    st.markdown('<div class="kicker">CONTROL CONSOLE / 01</div>', unsafe_allow_html=True)
    st.markdown('## Experiment settings')
    st.caption('All controls update the same synthetic radar scene. No hardware or internet is required after installation.')
    clutter_pct = st.slider('Stationary clutter strength', 0, 100, step=1, key='clutter_pct', help='Relative simulated stationary-reflector amplitude; not a clutter probability.')
    speed = st.slider('Target radial speed (m/s)', 0.0, 75.0, step=1.0, key='speed')
    target_range = st.slider('Target range (m)', 950, 4500, step=50, key='target_range')
    enable_mti = st.toggle('Apply MTI clutter suppression',key='apply_mti')
    st.divider()
    st.button('↺ Reset demonstration settings', use_container_width=True, on_click=reset_controls)
    st.markdown('<div class="sec-title">RADAR MODEL</div>',unsafe_allow_html=True)
    st.caption('10 GHz carrier · 4 kHz PRF · 10 MHz chirp bandwidth · 48 coherent pulses')
    st.caption('Stationary point scatterers + one moving drone-like point target + receiver noise.')
    st.caption('Simulation only: not a validated airport or automotive radar performance model.')

result = simulate(clutter_pct, speed, target_range)
blind = abs(result.mti_gain)<0.12
near_zero = speed < 1
state = ('MTI NULL / TARGET MAY FADE' if blind else 'MOVING TARGET RESPONSE')

left,right=st.columns([.77,.23],vertical_alignment='bottom')
with left:
    st.markdown('<div class="kicker">SELECTED TOPICS IN SIGNAL PROCESSING / LIVE DEMONSTRATION</div>',unsafe_allow_html=True)
    st.markdown('<div class="main-title">RADAR <span style="color:#5de2ca">/ ECHO LAB</span></div>',unsafe_allow_html=True)
    st.markdown('<div class="lead">Follow one synthetic RF echo through baseband processing, matched filtering and stationary-clutter suppression.</div>',unsafe_allow_html=True)
with right:
    st.markdown(f'<div class="little-tag">● {"MTI ACTIVE" if enable_mti else "MTI DISABLED"} · SYNTHETIC DATA</div>',unsafe_allow_html=True)

k1,k2,k3,k4 = st.columns(4)
k1.metric('Designed range resolution',f'{RESOLUTION_M:.1f} m')
k2.metric('Stationary clutter reduction',f'{result.suppression_db:.1f} dB' if enable_mti else 'OFF')
k3.metric('MTI target amplitude factor',f'{result.mti_gain:.2f}×' if enable_mti else '1.00×')
k4.metric('First MTI blind speed',f'{BLIND_SPEED_M_S:.1f} m/s')

if blind and enable_mti:
    st.warning('**Engineering limitation:** At zero radial speed or a blind speed (~60 m/s), a two-pulse MTI canceller can also reject the target. Its moving-target response is near zero. This is not a software bug.')
elif speed>UNAMBIGUOUS_SPEED_M_S:
    st.info(f'**Doppler aliasing:** {speed:.0f} m/s is above the ±{UNAMBIGUOUS_SPEED_M_S:.1f} m/s unambiguous Doppler interval for this PRF. The response wraps in the Doppler display; MTI filtering can still operate.')


def base_fig(h=345):
    f=go.Figure()
    f.update_layout(height=h, margin=dict(l=45,r=18,t=35,b=40),paper_bgcolor=PANEL,plot_bgcolor=PANEL,
                    font=dict(family='Inter,Arial,sans-serif',color=INK,size=12),
                    xaxis=dict(showgrid=True,gridcolor=GRID,zeroline=False,tickfont=dict(color=MUTED)),
                    yaxis=dict(showgrid=True,gridcolor=GRID,zeroline=False,tickfont=dict(color=MUTED)),
                    legend=dict(orientation='h',yanchor='bottom',y=1.02,x=0,font=dict(size=11)),
                    hovermode='x unified')
    return f

ranges=result.range_m
valid=(ranges>=400)&(ranges<=5600)
plot=base_fig(370)
plot.add_trace(go.Scatter(x=ranges[valid],y=result.db_pc_range[valid],mode='lines',name='Without MTI',line=dict(color=ORANGE,width=1.7)))
if enable_mti:
    plot.add_trace(go.Scatter(x=ranges[valid],y=result.db_mti_range[valid],mode='lines',name='After MTI',line=dict(color=CYAN,width=2.2)))
plot.add_vline(x=target_range,line_width=1.5,line_dash='dash',line_color=BLUE)
plot.add_annotation(x=target_range,y=4,text='SIMULATED TARGET RANGE',font=dict(size=10,color=BLUE),showarrow=False,yanchor='bottom')
plot.update_layout(title=dict(text='RANGE PROFILE / SAME RECEIVED SIGNAL',x=.03,font=dict(size=13,color=INK)))
plot.update_xaxes(title='Range (m)',range=[400,5600])
plot.update_yaxes(title='Amplitude (dB re. strongest unfiltered bin)',range=[-65,9])

# The polar display is a conceptual locator only: the signal model does not simulate bearings.
def radar_html():
    cr=result.clutter_ranges
    count=round(len(cr)*clutter_pct/110)
    bits=[]
    for i,r in enumerate(cr[:count]):
        ang=((i*137.51)%360)*math.pi/180
        rad=min(.46,max(.06,r/5600*.45))
        x=50+rad*100*math.cos(ang); y=50+rad*100*math.sin(ang)
        op=.18 if enable_mti else .62
        sz='3px' if enable_mti else '5px'
        bits.append(f'<span class="p" style="left:{x:.2f}%;top:{y:.2f}%;width:{sz};height:{sz};opacity:{op}"></span>')
    a=-.66; rad=(target_range/5600)*43
    x=50+rad*math.cos(a); y=50+rad*math.sin(a)
    target_op = 0.10 if (enable_mti and blind) else .98
    bits.append(f'<span class="target" style="left:{x:.2f}%;top:{y:.2f}%;opacity:{target_op}"></span>')
    body=''.join(bits)
    return f'''<!DOCTYPE html><html><head><style>
*{{box-sizing:border-box}}body{{background:{PANEL};margin:0;color:{MUTED};font:12px Inter,Arial,sans-serif}}
.wrap{{height:397px;border:1px solid {BORDER};border-radius:12px;padding:14px;overflow:hidden;background:radial-gradient(circle at 50% 46%,#0f2e38 0%,#081a27 58%,#0b1b2a 100%)}}
.head{{font-size:12px;font-weight:750;color:{INK};letter-spacing:1px;padding:2px 4px}}
.radar{{position:relative;margin:15px auto 0;width:min(295px,83%);aspect-ratio:1/1;border-radius:50%;border:1px solid #2b5960;background:repeating-radial-gradient(circle at 50% 50%,transparent 0 35px,#1c4950 36px 37px,transparent 38px 73px),linear-gradient(#1b434a44 1px,transparent 1px),linear-gradient(90deg,#1b434a44 1px,transparent 1px);background-size:100% 100%,50% 50%,50% 50%;overflow:hidden}}
.radar:after{{content:'';position:absolute;inset:0;border-radius:50%;background:conic-gradient(from 0deg,transparent 0deg,transparent 309deg,#5de2ca00 310deg,#5de2ca50 345deg,#5de2caad 359deg,transparent 360deg);animation:spin 5s linear infinite;mix-blend-mode:screen}}
@keyframes spin{{to{{transform:rotate(360deg)}}}}
.p,.target{{position:absolute;z-index:2;transform:translate(-50%,-50%);border-radius:50%;background:{CYAN};box-shadow:0 0 8px #5de2ca}}
.target{{width:9px;height:9px;background:{ORANGE};box-shadow:0 0 0 5px #ffab6a33,0 0 14px {ORANGE};z-index:3}}
.center{{position:absolute;top:50%;left:50%;width:6px;height:6px;transform:translate(-50%,-50%);background:{CYAN};border-radius:50%;z-index:4}}
.footer{{text-align:center;margin-top:11px;font-size:10px;color:{MUTED}}}
</style></head><body><div class="wrap"><div class="head">CONCEPTUAL RADAR SCOPE</div><div class="radar">{body}<span class="center"></span></div><div class="footer">SWEEP ANIMATED · BEARING NOT MODELED · TARGET IN ORANGE</div></div></body></html>'''

st.markdown('<div class="sec-title">THE DETECTION CHALLENGE</div>',unsafe_allow_html=True)
a,b=st.columns([1.7,1])
with a:
    st.plotly_chart(plot,use_container_width=True,config={'displayModeBar':False})
with b:
    components.html(radar_html(),height=403,scrolling=False)

st.markdown('<div class="sec-title">INSIDE THE PROCESSING CHAIN</div>',unsafe_allow_html=True)
tab_iq,tab_pc,tab_mti=st.tabs(['01 / I·Q BASEBAND','02 / PULSE COMPRESSION','03 / CLUTTER + DOPPLER'])
with tab_iq:
    a,b=st.columns([1.45,1])
    with a:
        g=base_fig(325)
        g.add_trace(go.Scatter(x=result.iq_t_ms,y=result.iq_i,name='I / in-phase',line=dict(color=CYAN,width=2.1)))
        g.add_trace(go.Scatter(x=result.iq_t_ms,y=result.iq_q,name='Q / quadrature',line=dict(color=ORANGE,width=2.1)))
        g.update_layout(title='TWO COMPONENTS OF THE SAME COMPLEX SIGNAL')
        g.update_xaxes(title='Slow time (ms)');g.update_yaxes(title='Normalized amplitude',range=[-1.3,1.3]);st.plotly_chart(g,use_container_width=True,config={'displayModeBar':False})
    with b:
        st.markdown('#### Why I/Q matters')
        st.write('The receiver translates the echo to complex baseband. Its **in-phase (I)** and **quadrature (Q)** values preserve amplitude and phase. Phase change across repeated pulses carries Doppler motion information.')
        st.code('z = I + 1j * Q',language='python')
        st.caption('I/Q graph is an isolated idealized Doppler-tone illustration; the range plots use the full simulated noisy radar scene.')
with tab_pc:
    a,b=st.columns(2)
    with a:
        f1=base_fig(320)
        raw_mag=np.abs(result.raw[0]); raw_mag=raw_mag/(raw_mag.max()+1e-12)
        f1.add_trace(go.Scatter(x=ranges[valid],y=raw_mag[valid],line=dict(color=ORANGE,width=1.5),name='Received |baseband|'))
        f1.update_layout(title='BEFORE / RECEIVED CHIRPED ECHO')
        f1.update_xaxes(title='Apparent range coordinate (m)');f1.update_yaxes(title='Normalized sample magnitude',range=[0,1.08]);st.plotly_chart(f1,use_container_width=True,config={'displayModeBar':False})
    with b:
        f2=base_fig(320)
        comp_mag=np.abs(result.compressed[0]);comp_mag/=comp_mag.max()+1e-12
        f2.add_trace(go.Scatter(x=ranges[valid],y=comp_mag[valid],line=dict(color=CYAN,width=1.7),name='Matched-filter output'))
        f2.update_layout(title='AFTER / MATCHED-FILTER RESPONSE')
        f2.update_xaxes(title='Range (m)');f2.update_yaxes(title='Normalized magnitude',range=[0,1.08]);st.plotly_chart(f2,use_container_width=True,config={'displayModeBar':False})
    st.caption(f'Pulse compression uses a matched filter: y = x * conj(reverse(chirp)). For a {BW/1e6:.0f} MHz chirp, ideal range resolution is about {RESOLUTION_M:.1f} m. Axes are normalized independently to show waveform shape; this is not an SNR comparison.')
with tab_mti:
    a,b=st.columns(2)
    def map_fig(z,txt):
        f=go.Figure(go.Heatmap(x=ranges[::3],y=result.doppler_speed,z=z[:,::3],zmin=-60,zmax=0,
             colorscale=[[0,'#0a1c2a'],[.3,'#13505b'],[.67,'#32b6a4'],[.85,'#ffb36f'],[1,'#fff0bf']],showscale=False,hovertemplate='Range %{x:.0f} m<br>Radial speed %{y:.1f} m/s<br>Relative %{z:.1f} dB<extra></extra>'))
        f.update_layout(height=365,margin=dict(l=55,r=10,t=45,b=45),title=dict(text=txt,x=.035,font=dict(color=INK,size=13)),paper_bgcolor=PANEL,plot_bgcolor=PANEL,font=dict(color=INK,size=11))
        f.update_xaxes(title='Range (m)',range=[400,5600],showgrid=False,gridcolor=GRID)
        f.update_yaxes(title='Aliased radial speed (m/s)',showgrid=False)
        return f
    with a:st.plotly_chart(map_fig(result.range_doppler_db,'BEFORE / STRONG ZERO-DOPPLER CLUTTER'),use_container_width=True,config={'displayModeBar':False})
    with b:st.plotly_chart(map_fig(result.mti_doppler_db,'AFTER / TWO-PULSE CANCELLER'),use_container_width=True,config={'displayModeBar':False})
    st.caption('Doppler data uses FFT across 48 consecutive pulse-compressed returns. Colors share the same dB scale. This tab shows both maps regardless of the display toggle so the processing difference remains visible.')

st.divider()
st.markdown('<div class="kicker">FOUR-MINUTE CLASSROOM DEMO / SUGGESTED SCRIPT</div>',unsafe_allow_html=True)
st.markdown('**1.** Start at 78% clutter, 18 m/s: point to the target range and raw-vs-MTI curve.  **2.** Toggle MTI off/on: compare stationary echoes.  **3.** Set target speed to **0 m/s**, then **60 m/s**: explain slow or blind-speed targets may be removed too.  **4.** Return to **18 m/s**, open Pulse Compression and Doppler tabs.')
st.caption('Caution: Outputs illustrate idealized clutter cancellation and known ground-truth target location. MTI alone is not a complete target detector, classifier, or drone identification system.')
