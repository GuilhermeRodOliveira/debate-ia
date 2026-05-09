import streamlit as st
import openai
from streamlit_paste_button import paste_image_button
from dotenv import load_dotenv
from PIL import Image
import base64, io, hashlib, os, requests

load_dotenv()
OPENAI_KEY = os.getenv("OPENAI_KEY")
GROQ_KEY   = os.getenv("GROQ_KEY")

st.set_page_config(page_title="Debate Multi-IA", page_icon="🤖", layout="wide")

st.markdown("""
<style>
  .block-container { padding: 1.2rem 2rem 1rem !important; max-width: 100% !important; }
  .stApp, body { background: #F5F5F5 !important; }

  h1 { font-size: 1.4rem !important; color: #111 !important; margin: 0 !important; font-weight: 700; }

  /* abas */
  .stTabs [data-baseweb="tab-list"] {
    background: #fff; border-radius: 8px; border: 1px solid #e0e0e0;
    padding: 3px; gap: 2px;
  }
  .stTabs [data-baseweb="tab"] {
    background: transparent; border-radius: 6px;
    color: #666; font-size: 0.8rem; padding: 4px 12px;
  }
  .stTabs [aria-selected="true"] { background: #F5F5F5 !important; color: #111 !important; }
  .stTabs [data-baseweb="tab-panel"] { padding: 0.5rem 0 0; }

  /* painéis */
  .painel {
    background: #fff;
    border: 1.5px solid #e0e0e0;
    border-radius: 10px;
    padding: 0.9rem 1.1rem;
    height: 55vh;
    overflow-y: auto;
  }
  .painel .label {
    font-size: 0.68rem; letter-spacing: 0.1em; text-transform: uppercase;
    font-weight: 700; margin-bottom: 0.5rem;
    position: sticky; top: 0; background: #fff; padding: 2px 0 6px;
  }
  .painel .body { color: #222; font-size: 0.88rem; line-height: 1.65; }

  .gpt-panel  { border-color: #2563eb; }
  .gpt-panel .label  { color: #2563eb; }
  .groq-panel { border-color: #ea580c; }
  .groq-panel .label { color: #ea580c; }
  .final-panel { border-color: #7c3aed; }
  .final-panel .label { color: #7c3aed; }

  /* resposta final no topo */
  .final-top {
    background: #fff;
    border: 2px solid #7c3aed;
    border-radius: 10px;
    padding: 0.9rem 1.2rem;
    margin-bottom: 1rem;
  }
  .final-top .label {
    font-size: 0.68rem; letter-spacing: 0.1em; text-transform: uppercase;
    font-weight: 700; color: #7c3aed; margin-bottom: 0.4rem;
  }
  .final-top .body { color: #111; font-size: 0.92rem; line-height: 1.7; }

  .tag-igual     { display:inline-block; background:#dcfce7; color:#166534;
                   border-radius:99px; padding:2px 12px; font-size:0.72rem;
                   font-weight:600; margin-bottom:0.7rem; }
  .tag-diferente { display:inline-block; background:#fff7ed; color:#9a3412;
                   border-radius:99px; padding:2px 12px; font-size:0.72rem;
                   font-weight:600; margin-bottom:0.7rem; }

  footer { display:none !important; }
  #MainMenu { display:none !important; }
  .stFileUploader { background: #fff; border-radius: 8px; }
</style>
""", unsafe_allow_html=True)

# ── Helpers ────────────────────────────────────
def to_b64(img: Image.Image) -> str:
    if img.mode in ("RGBA", "P"):
        img = img.convert("RGB")
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    return base64.b64encode(buf.getvalue()).decode()

def img_hash(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return hashlib.md5(buf.getvalue()).hexdigest()

def load_pdf(data: bytes) -> Image.Image:
    try:
        import fitz
        doc = fitz.open(stream=data, filetype="pdf")
        pix = doc[0].get_pixmap(matrix=fitz.Matrix(2, 2))
        return Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
    except ImportError:
        st.error("Instale o PyMuPDF: pip install pymupdf")
        st.stop()

def gpt(prompt: str, b64: str | None = None) -> str:
    c = openai.OpenAI(api_key=OPENAI_KEY)
    content = [{"type": "text", "text": prompt}]
    if b64:
        content.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}})
    return c.chat.completions.create(
        model="gpt-4o", messages=[{"role": "user", "content": content}]
    ).choices[0].message.content

def groq_call(prompt: str, b64: str | None = None) -> str:
    c = openai.OpenAI(api_key=GROQ_KEY, base_url="https://api.groq.com/openai/v1")
    content = [{"type": "text", "text": prompt}]
    if b64:
        content.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}})
    return c.chat.completions.create(
        model="meta-llama/llama-4-scout-17b-16e-instruct",
        messages=[{"role": "user", "content": content}], max_tokens=1024,
    ).choices[0].message.content

def box(css: str, label: str, body: str) -> str:
    return f"""<div class="painel {css}">
      <div class="label">{label}</div>
      <div class="body">{body.replace(chr(10), '<br>')}</div>
    </div>"""

# ── Prompts ────────────────────────────────────
P_RESP   = "Olhe este print e responda/resolva diretamente. Não descreva a imagem. Seja direto e objetivo."
P_CHECK  = lambda a, b: f"Essas duas respostas concordam na essência? Responda só: IGUAL ou DIFERENTE\n\nIA1:{a}\n\nIA2:{b}"
P_REBATE = lambda outra: f'A outra IA respondeu: "{outra}"\nConcorda? Se não, corrija. Seja breve.'
P_FINAL  = lambda r1,r2,d1,d2: f"Consolide a resposta final correta. Objetivo, sem citar as IAs.\n\nR1:{r1}\nR2:{r2}\nDebate1:{d1}\nDebate2:{d2}"

# ── Header ─────────────────────────────────────
st.markdown("# 🤖 Debate Multi-IA")
st.markdown("<p style='color:#888;font-size:0.82rem;margin:0 0 0.8rem'>Escolha como enviar a imagem abaixo</p>",
            unsafe_allow_html=True)

# ── Entrada de imagem ───────────────────────────
tab1, tab2, tab3, tab4 = st.tabs(["📋 Colar (Ctrl+V)", "📁 Upload / PDF", "🔗 URL", "📷 Câmera"])
img: Image.Image | None = None

with tab1:
    pasted = paste_image_button(label="Clique aqui e cole (Ctrl+V)", key="paste")
    if pasted.image_data:
        img = pasted.image_data.convert("RGB")

with tab2:
    up = st.file_uploader("PNG · JPG · WEBP · BMP · GIF · PDF",
                           type=["png","jpg","jpeg","webp","bmp","gif","pdf"],
                           label_visibility="visible")
    if up:
        img = load_pdf(up.read()) if up.type == "application/pdf" \
              else Image.open(up).convert("RGB")

with tab3:
    url = st.text_input("URL da imagem:", placeholder="https://exemplo.com/imagem.jpg",
                        label_visibility="collapsed")
    if url:
        try:
            img = Image.open(io.BytesIO(requests.get(url, timeout=10).content)).convert("RGB")
        except Exception as e:
            st.error(f"Erro ao carregar URL: {e}")

with tab4:
    cam = st.camera_input("", label_visibility="collapsed")
    if cam:
        img = Image.open(cam).convert("RGB")

if img is None:
    st.stop()

# ── Detecta imagem nova ─────────────────────────
h = img_hash(img)
if st.session_state.get("hash") != h:
    st.session_state.update({
        "hash": h, "r_gpt": "", "r_groq": "",
        "d_gpt": "", "d_groq": "", "final": "",
        "iguais": True, "status": "novo"
    })

# ── Processa ────────────────────────────────────
if st.session_state["status"] == "novo":
    b64 = to_b64(img)

    with st.spinner("Consultando IAs…"):
        try:    r_gpt  = gpt(P_RESP, b64)
        except Exception as e: r_gpt = f"[Erro: {e}]"
        try:    r_groq = groq_call(P_RESP, b64)
        except Exception as e: r_groq = f"[Erro: {e}]"

    try:    check = gpt(P_CHECK(r_gpt, r_groq)).strip().upper()
    except: check = "DIFERENTE"

    iguais = "IGUAL" in check
    d_gpt = d_groq = final = ""

    if not iguais:
        with st.spinner("Debatendo…"):
            try:    d_gpt  = gpt(P_REBATE(r_groq))
            except: d_gpt  = ""
            try:    d_groq = groq_call(P_REBATE(r_gpt))
            except: d_groq = ""
        try:    final = gpt(P_FINAL(r_gpt, r_groq, d_gpt, d_groq))
        except: final = r_gpt
    else:
        final = r_gpt

    st.session_state.update({
        "r_gpt": r_gpt, "r_groq": r_groq,
        "d_gpt": d_gpt, "d_groq": d_groq,
        "final": final, "iguais": iguais, "status": "pronto"
    })
    st.rerun()

# ── Resultado ───────────────────────────────────
if st.session_state["status"] == "pronto":
    iguais = st.session_state["iguais"]
    r_gpt  = st.session_state["r_gpt"]
    r_groq = st.session_state["r_groq"]
    d_gpt  = st.session_state["d_gpt"]
    d_groq = st.session_state["d_groq"]
    final  = st.session_state["final"]

    # ── Resposta final SEMPRE no topo ──────────
    st.markdown(f"""<div class="final-top">
      <div class="label">✅ Resposta Final</div>
      <div class="body">{final.replace(chr(10),'<br>')}</div>
    </div>""", unsafe_allow_html=True)

    tag = '<span class="tag-igual">✓ As IAs concordaram</span>' if iguais \
          else '<span class="tag-diferente">⚡ As IAs discordaram e debateram</span>'
    st.markdown(tag, unsafe_allow_html=True)

    # ── Colunas abaixo ─────────────────────────
    if iguais:
        c1, c2, c3 = st.columns([1, 1, 1])
        with c1: st.image(img, use_container_width=True)
        with c2: st.markdown(box("gpt-panel",  "🔵 GPT-4o", r_gpt),  unsafe_allow_html=True)
        with c3: st.markdown(box("groq-panel", "🟠 Groq",   r_groq), unsafe_allow_html=True)
    else:
        c1, c2, c3 = st.columns([1, 1, 1])
        with c1: st.image(img, use_container_width=True)
        with c2:
            txt = f"{r_gpt}<br><br><i style='color:#999'>— rebate —</i><br>{d_gpt}" if d_gpt else r_gpt
            st.markdown(box("gpt-panel", "🔵 GPT-4o", txt), unsafe_allow_html=True)
        with c3:
            txt = f"{r_groq}<br><br><i style='color:#999'>— rebate —</i><br>{d_groq}" if d_groq else r_groq
            st.markdown(box("groq-panel", "🟠 Groq", txt), unsafe_allow_html=True)