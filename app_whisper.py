"""
字幕生成 Gradio 界面 - 基于 FunASR Paraformer-Large
"""
import os
import re

# 防止 macOS 上多个 OpenMP 运行时冲突
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('KMP_DUPLICATE_LIB_OK', 'TRUE')

# 将 FunASR 模型缓存到项目目录，禁止联网（离线模式）
_PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
os.makedirs(os.path.join(_PROJECT_DIR, "models"), exist_ok=True)
os.environ.setdefault('MODELSCOPE_CACHE', _PROJECT_DIR)
os.environ.setdefault('MODELSCOPE_OFFLINE', '1')

# 必须在 import gradio 之前导入 funasr，否则 gradio 的某个依赖会干扰 AutoModel 初始化
from funasr import AutoModel as _FunASRAutoModel

import subprocess
import tempfile
import gradio as gr

# FunASR 模型延迟初始化
_funasr_model = None


def _get_model():
    global _funasr_model
    if _funasr_model is None:
        print("[FunASR] 加载模型中（首次使用，可能需要下载）...")
        _funasr_model = _FunASRAutoModel(
            model="paraformer-zh",
            vad_model="fsmn-vad",
            punc_model="ct-punc",
            disable_update=True,
        )
        print("[FunASR] 模型加载完成")
    return _funasr_model


def extract_audio(video_path: str) -> str:
    """从视频提取音频"""
    tmp = tempfile.mktemp(suffix=".wav")
    subprocess.run(
        ["ffmpeg", "-y", "-i", video_path, "-ar", "16000", "-ac", "1", "-vn", tmp],
        check=True, capture_output=True,
    )
    return tmp


def format_timestamp(seconds: float) -> str:
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    ms = int((seconds - int(seconds)) * 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


# 字幕段尾标点：SRT/VTT 输出时统一去掉，避免每句字幕以一个标点结束。
# 命中即连续剥除，覆盖中英文句读、省略号「……」与破折号「——」。
# 只作用于输出文本，不改 seg["text"] 本身——_align_check 依赖原文做对齐校验。
_TRAILING_PUNCT = re.compile(r'[，。！？、；：,.!?;:…—]+$')


def subtitle_text(text: str) -> str:
    """输出用字幕文本：去首尾空白并剥掉段尾标点。"""
    return _TRAILING_PUNCT.sub('', str(text).strip())


def to_srt(segments) -> str:
    lines = []
    for i, seg in enumerate(segments, 1):
        lines.append(str(i))
        lines.append(f"{format_timestamp(seg['start'])} --> {format_timestamp(seg['end'])}")
        lines.append(subtitle_text(seg["text"]))
        lines.append("")
    return "\n".join(lines)


def to_vtt(segments) -> str:
    lines = ["WEBVTT", ""]
    for seg in segments:
        start = format_timestamp(seg["start"]).replace(",", ".")
        end = format_timestamp(seg["end"]).replace(",", ".")
        lines.append(f"{start} --> {end}")
        lines.append(subtitle_text(seg["text"]))
        lines.append("")
    return "\n".join(lines)


# ── 科目热词预设 ──────────────────────────────────────────────────────────────
SUBJECT_HOTWORDS = {
    "通用考研": (
        "考研 择校 择专业 报录比 国家线 复试线 一区 二区 调剂 "
        "学硕 专硕 自划线 九八五 211 双一流 双非 "
        "马原 毛中特 新思想 史纲 思修 法基 时政 "
        "单选题 多选题 分析题 肖八 肖四 考纲 押题 "
        "腿姐 徐涛 陆寓丰 陈笑也"
    ),
    "马原": (
        "马克思主义 唯物辩证法 质量互变 否定之否定 对立统一 "
        "辩证唯物主义 形而上学 主观唯心主义 客观唯心主义 "
        "历史唯物主义 社会存在 社会意识 生产力 生产关系 经济基础 上层建筑 "
        "使用价值 不变资本 可变资本 绝对剩余价值 相对剩余价值 "
        "资本有机构成 平均利润 生产价格 金融资本 国家垄断资本主义 经济危机 "
        "感性认识 理性认识 绝对真理 相对真理 价值规律"
    ),
    "史纲": (
        "洋务运动 戊戌变法 辛亥革命 新文化运动 五四运动 "
        "中共一大 中共二大 中共三大 南昌起义 秋收起义 "
        "古田会议 遵义会议 瓦窑堡会议 洛川会议 "
        "西安事变 卢沟桥事变 百团大战 中共七大 重庆谈判 双十协定 "
        "辽沈战役 淮海战役 平津战役 渡江战役 七届二中全会 开国大典 "
        "抗美援朝 土地改革 三大改造 中共八大 "
        "十一届三中全会 家庭联产承包责任制 经济特区 十八大 十九大 二十大"
    ),
    "毛中特·新思想": (
        "毛中特 新民主主义革命 社会主义改造 邓小平理论 科学发展观 "
        "习近平新时代中国特色社会主义思想 十个明确 十四个坚持 十三个方面成就 "
        "中国式现代化 新质生产力 高质量发展 新发展理念 新发展格局 供给侧结构性改革 "
        "五位一体 四个全面 全过程人民民主 共同富裕 自我革命 伟大建党精神 "
        "人类命运共同体 一带一路 总体国家安全观 乡村振兴"
    ),
    "思修法基": (
        "人生观 价值观 道德观 法治观 理想 信念 "
        "中国精神 爱国主义 民族精神 时代精神 社会主义核心价值观 "
        "社会公德 职业道德 家庭美德 个人品德 道德修养 志愿服务 诚信友善 "
        "全面依法治国 法治思维 法治权威 宪法尊严 人权保障 公平正义 "
        "法治国家 法治政府 法治社会 民法典 刑法 行政法"
    ),
}

DEFAULT_SUBJECT = "通用考研"
DEFAULT_HOTWORD = SUBJECT_HOTWORDS[DEFAULT_SUBJECT]


def load_preset(subject: str) -> str:
    return SUBJECT_HOTWORDS.get(subject, "")


def _normalize(text: str) -> str:
    """去除空白和标点，仅保留汉字、字母、数字，用于文本对比"""
    import re
    return re.sub(r'[^\u4e00-\u9fffA-Za-z0-9]', '', text)


def _align_with_funasr(audio_path: str, script: str, hotword: str) -> dict:
    """
    用 FunASR Paraformer 字符级时间戳做强制对齐：
    1. 以 script 为 hotword 转写，获取字符级时间戳（毫秒）
    2. 字符级 diff 将脚本句子映射到对应时间区间
    3. 文本保留原始脚本，时间戳来自实际转写
    """
    import re, difflib

    model = _get_model()
    combined_hotword = (hotword + " " + script).strip() if hotword else script
    res = model.generate(
        input=audio_path,
        hotword=combined_hotword,
        batch_size_s=300,
    )

    if not res:
        return {'segments': [], 'char_timestamps': []}

    raw_text = res[0].get('text', '')
    timestamps = res[0].get('timestamp', [])  # [[start_ms, end_ms], ...] per char

    if not timestamps:
        fallback_chars = [{'char': ch, 'start': 0.0, 'end': 0.0} for ch in script]
        return {'segments': [{'start': 0.0, 'end': 0.0, 'text': script}], 'char_timestamps': fallback_chars}

    # 字符级时间映射：trans_chars[i] 对应 char_times[i]
    trans_chars = list(raw_text)
    char_times = []
    for i, _ in enumerate(trans_chars):
        if i < len(timestamps):
            s_ms, e_ms = timestamps[i]
            char_times.append((s_ms / 1000.0, e_ms / 1000.0))
        elif char_times:
            char_times.append(char_times[-1])
        else:
            char_times.append((0.0, 0.0))

    # 构建 trans_norm 及 norm_idx → char_times 映射
    trans_norm_list = []
    norm_to_idx = []
    for i, ch in enumerate(trans_chars):
        n = _normalize(ch)
        if n:
            for c in n:
                trans_norm_list.append(c)
                norm_to_idx.append(i)
    trans_norm = ''.join(trans_norm_list)
    script_norm = _normalize(script)

    if not trans_norm or not script_norm:
        t0 = char_times[0][0] if char_times else 0.0
        t1 = char_times[-1][1] if char_times else 0.0
        fallback_chars = [{'char': ch, 'start': t0, 'end': t1} for ch in script]
        return {'segments': [{'start': t0, 'end': t1, 'text': script}], 'char_timestamps': fallback_chars}

    # 字符级 diff：script_norm → trans_norm
    sm = difflib.SequenceMatcher(None, script_norm, trans_norm, autojunk=False)
    s2t = [None] * len(script_norm)
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        for k in range(i2 - i1):
            frac = k / max(i2 - i1, 1)
            s2t[i1 + k] = j1 + round(frac * max(j2 - j1, 0))

    def sc_to_time(sc: int, use_end: bool = False) -> float:
        sc = max(0, min(sc, len(script_norm) - 1))
        tc = s2t[sc]
        if tc is None:
            return char_times[-1][1] if use_end else char_times[0][0]
        tc = max(0, min(tc, len(trans_norm_list) - 1))
        orig_idx = norm_to_idx[tc]
        return char_times[orig_idx][1] if use_end else char_times[orig_idx][0]

    # 按标点分句
    sentences = [s for s in re.split(r'(?<=[。！？…!?])\s*', script.strip()) if s.strip()]
    if not sentences:
        sentences = [script.strip()]

    segments, sc_pos = [], 0
    for i, sent in enumerate(sentences):
        sn = _normalize(sent)
        sc_end = sc_pos + len(sn)
        t_start = sc_to_time(sc_pos, use_end=False)
        t_end = char_times[-1][1] if i == len(sentences) - 1 else sc_to_time(sc_end - 1, use_end=True)
        segments.append({'start': t_start, 'end': max(t_start + 0.1, t_end), 'text': sent})
        sc_pos += len(sn)

    # ── 字符级时间戳：为 script 每个字符找到对应时间区间 ──────────────────
    # sc_norm_pos 追踪在 script_norm 中的位置
    sc_norm_pos = 0
    char_timestamps = []
    for ch in script:
        n = _normalize(ch)
        if n:  # 有效字符（汉字/字母/数字）
            if sc_norm_pos < len(s2t) and s2t[sc_norm_pos] is not None:
                tc = min(s2t[sc_norm_pos], len(norm_to_idx) - 1)
                orig_idx = norm_to_idx[tc]
                t_s, t_e = char_times[orig_idx]
            else:
                t_s = char_timestamps[-1]['end'] if char_timestamps else 0.0
                t_e = t_s
            sc_norm_pos += 1
        else:  # 标点/空格：继承上一个字符的结束时间
            t_s = char_timestamps[-1]['end'] if char_timestamps else 0.0
            t_e = t_s
        char_timestamps.append({
            'char':  ch,
            'start': round(t_s, 3),
            'end':   round(t_e, 3),
        })

    return {'segments': segments, 'char_timestamps': char_timestamps}


def _funasr_to_segments(res: list) -> tuple:
    """将 FunASR 输出转为 (full_text, segments) 格式"""
    if not res:
        return '', []

    full_text = res[0].get('text', '').strip()

    # 优先用 sentence_info（VAD 分句后有时间轴）
    sentence_info = res[0].get('sentence_info', [])
    if sentence_info:
        segments = [
            {
                'start': s['start'] / 1000.0,
                'end': s['end'] / 1000.0,
                'text': s['text'],
            }
            for s in sentence_info
        ]
        return full_text, segments

    # 回退：用字符级时间戳构建单段
    timestamps = res[0].get('timestamp', [])
    if timestamps:
        start_s = timestamps[0][0] / 1000.0
        end_s = timestamps[-1][1] / 1000.0
        segments = [{'start': start_s, 'end': end_s, 'text': full_text}]
    else:
        segments = [{'start': 0.0, 'end': 0.0, 'text': full_text}]

    return full_text, segments


MAX_SUBTITLE_CHARS = 20  # 每行字幕最多字符数


def _split_long_segments(segments: list, max_chars: int = MAX_SUBTITLE_CHARS) -> list:
    """
    将过长的字幕段切短：
    1. 先按次级标点（，；、,;）切分
    2. 仍超长则用 jieba 按词边界打包，避免在词中间截断
    3. 时间按字符数比例线性分配
    """
    import re
    try:
        import jieba
        _has_jieba = True
    except ImportError:
        _has_jieba = False

    def _pack_by_words(text: str, max_c: int) -> list:
        """按词边界贪心打包，保证不在词中间截断"""
        if _has_jieba:
            tokens = list(jieba.cut(text))
        else:
            tokens = list(text)
        lines, current = [], ""
        for tok in tokens:
            if len(current) + len(tok) <= max_c:
                current += tok
            else:
                if current:
                    lines.append(current)
                while len(tok) > max_c:
                    lines.append(tok[:max_c])
                    tok = tok[max_c:]
                current = tok
        if current:
            lines.append(current)
        return lines

    result = []
    for seg in segments:
        text = seg["text"].strip()
        if len(text) <= max_chars:
            result.append(seg)
            continue

        # 第一步：按标点切分（句末 > 逗号类 > 破折号，标点保留在句尾）
        parts = re.split(r'(?<=[。！？…!?，；、,;])|(?<=——)', text)
        parts = [p for p in parts if p.strip()]

        # 第二步：仍超长的片段用 jieba 词边界打包兜底
        final_parts = []
        for part in parts:
            if len(part) <= max_chars:
                final_parts.append(part)
            else:
                final_parts.extend(_pack_by_words(part, max_chars))

        if len(final_parts) <= 1:
            result.append(seg)
            continue

        # 按字符数比例分配时间
        total = sum(len(p) for p in final_parts)
        duration = seg["end"] - seg["start"]
        t = seg["start"]
        for i, part in enumerate(final_parts):
            frac = len(part) / total
            t_end = seg["end"] if i == len(final_parts) - 1 else t + duration * frac
            result.append({"start": round(t, 3), "end": round(t_end, 3), "text": part})
            t = t_end
    return result


def _align_check(original: str, segments: list) -> str:
    """对比原文与对齐后的文字，返回 Markdown 格式的校验报告"""
    import difflib
    aligned = ''.join(seg['text'] for seg in segments)
    orig_n = _normalize(original)
    alig_n = _normalize(aligned)

    if not orig_n:
        return ''

    matcher = difflib.SequenceMatcher(None, orig_n, alig_n)
    ratio = matcher.ratio()
    pct = ratio * 100

    diffs = []
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag != 'equal':
            orig_part = orig_n[i1:i2] or '（空）'
            alig_part = alig_n[j1:j2] or '（空）'
            diffs.append(f'- 原文: `{orig_part}` → 对齐: `{alig_part}`')

    if not diffs:
        return f'✅ **完全一致**（相似度 100%）'

    diff_str = '\n'.join(diffs)
    if pct >= 98:
        return f'✅ **对齐校验通过**（相似度 {pct:.1f}%）\n\n{diff_str}'
    elif pct >= 90:
        return f'⚠️ **对齐存在轻微差异**（相似度 {pct:.1f}%）\n\n{diff_str}'
    else:
        return f'❌ **对齐差异较大**（相似度 {pct:.1f}%），请检查音频与文案是否匹配\n\n{diff_str}'


def _merge_short_segments(segments: list, min_norm_chars: int = 5) -> list:
    """
    合并不完整的字幕片段，分两步：
    1. 顿号（、）结尾的段向后合并：列举未完，必须和下一段放在一起
    2. 有效字符数 < min_norm_chars 的段向前合并：避免孤立标点/短尾巴
    """
    if not segments:
        return segments

    # 第一步：顿号结尾向后合并
    step1 = []
    i = 0
    while i < len(segments):
        seg = dict(segments[i])
        while seg['text'].strip().endswith('、') and i + 1 < len(segments):
            i += 1
            nxt = segments[i]
            seg['text'] = seg['text'] + nxt['text']
            seg['end'] = nxt['end']
        step1.append(seg)
        i += 1

    # 第二步：过短片段向前合并
    result = [step1[0]]
    for seg in step1[1:]:
        if len(_normalize(seg['text'])) < min_norm_chars:
            result[-1]['text'] = result[-1]['text'] + seg['text']
            result[-1]['end'] = seg['end']
        else:
            result.append(seg)
    return result


def transcribe(file_path: str, output_format: str, script: str, hotword: str):
    if file_path is None:
        return "请先上传音频或视频文件", None, None, ''

    # 视频则先提取音频
    ext = os.path.splitext(file_path)[-1].lower()
    audio_path = file_path
    tmp_audio = None
    if ext in (".mp4", ".mov", ".avi", ".mkv", ".webm"):
        audio_path = extract_audio(file_path)
        tmp_audio = audio_path

    try:
        script = (script or "").strip()
        if script:
            # ── 强制对齐模式：文字已知，只找时间轴 ──────────────────────────
            print("[FunASR] 强制对齐模式")
            align_result = _align_with_funasr(audio_path, script, hotword or "")
            segments = align_result['segments']
            full_text = script
            check_result = _align_check(script, segments)
        else:
            # ── 普通转写模式 ──────────────────────────────────────────────
            print("[FunASR] 转写模式")
            model = _get_model()
            res = model.generate(
                input=audio_path,
                hotword=hotword or None,
                batch_size_s=300,
            )
            full_text, segments = _funasr_to_segments(res)
            check_result = ''
    finally:
        if tmp_audio and os.path.exists(tmp_audio):
            os.remove(tmp_audio)

    segments = _split_long_segments(segments)
    segments = _merge_short_segments(segments)
    srt_content = to_srt(segments)
    vtt_content = to_vtt(segments)

    out_dir = tempfile.mkdtemp()
    srt_path = os.path.join(out_dir, "subtitles.srt")
    vtt_path = os.path.join(out_dir, "subtitles.vtt")
    with open(srt_path, "w", encoding="utf-8") as f:
        f.write(srt_content)
    with open(vtt_path, "w", encoding="utf-8") as f:
        f.write(vtt_content)

    if output_format == "SRT":
        return full_text, srt_path, srt_content, check_result
    else:
        return full_text, vtt_path, vtt_content, check_result


with gr.Blocks(title="字幕生成") as demo:
    gr.Markdown("## 字幕生成\n基于 FunASR Paraformer-Large，中文识别精度高。填入文案后使用**强制对齐**模式，文字100%准确；不填则自动转写。")

    with gr.Row():
        with gr.Column():
            file_input = gr.File(
                label="上传音频 / 视频",
                file_types=[".mp3", ".wav", ".m4a", ".aac", ".flac", ".mp4", ".mov", ".avi", ".mkv"],
            )
            script_input = gr.Textbox(
                label="📝 文案（填写后启用强制对齐模式，推荐）",
                lines=8,
                placeholder="将已知文案粘贴到此处，模型将精确对齐音频时间轴，文字100%准确。\n不填则自动转写。",
            )
            with gr.Accordion("转写设置", open=False):
                format_select = gr.Radio(
                    choices=["SRT", "VTT"],
                    value="SRT",
                    label="输出格式",
                )
            with gr.Accordion("热词（提升专业术语识别准确率）", open=False):
                subject_select = gr.Radio(
                    choices=list(SUBJECT_HOTWORDS.keys()),
                    value=DEFAULT_SUBJECT,
                    label="科目预设",
                )
                hotword_input = gr.Textbox(
                    label="热词列表（空格分隔）",
                    value=DEFAULT_HOTWORD,
                    lines=4,
                    placeholder="填入容易识别错误的专有名词、术语，空格分隔",
                )
                subject_select.change(fn=load_preset, inputs=subject_select, outputs=hotword_input)
            run_btn = gr.Button("开始生成字幕", variant="primary", size="lg")

        with gr.Column():
            align_check = gr.Markdown('', label=None)
            text_output = gr.Textbox(label="文本内容", lines=10, interactive=False)
            file_output = gr.File(label="下载字幕文件")
            subtitle_preview = gr.Textbox(label="字幕预览", lines=15, interactive=False)

    run_btn.click(
        fn=transcribe,
        inputs=[file_input, format_select, script_input, hotword_input],
        outputs=[text_output, file_output, subtitle_preview, align_check],
    )


# ── 强制对齐 JSON API（供外部程序调用）─────────────────────────────────────
# 正确做法：先建 FastAPI app，加自定义路由，再挂载 Gradio，用 uvicorn 直接运行。
# demo.app 在 launch() 前是 None（Gradio 4.x），直接注册路由会丢失。

from fastapi import FastAPI as _FastAPI, Request as _FRequest
from fastapi.responses import JSONResponse as _JSONResponse


def _build_server(gradio_demo, host: str, port: int):
    """构建最终的 ASGI app：FastAPI 路由 + Gradio UI"""
    app = _FastAPI()

    @app.get("/ping")
    async def _ping():
        return _JSONResponse({"status": "ok"})

    @app.post("/align")
    async def _api_align(request: _FRequest):
        """
        输入：{ "audio_path": "...", "script": "完整口播文字" }
        输出：{ "segments": [...], "char_timestamps": [...] }
        """
        try:
            data = await request.json()
        except Exception:
            return _JSONResponse({"error": "invalid JSON"}, status_code=400)

        audio_path = (data.get("audio_path") or "").strip()
        script     = (data.get("script")     or "").strip()

        if not audio_path or not script:
            return _JSONResponse({"error": "audio_path and script are required"}, status_code=400)

        if not os.path.exists(audio_path):
            return _JSONResponse({"error": f"audio_path not found: {audio_path}"}, status_code=404)

        try:
            result = _align_with_funasr(audio_path, script, "")
            return _JSONResponse({
                "segments": [
                    {"start": s["start"], "end": s["end"], "text": s["text"]}
                    for s in result["segments"]
                ],
                "char_timestamps": result["char_timestamps"],
            })
        except Exception as e:
            return _JSONResponse({"error": str(e)}, status_code=500)

    # Gradio 挂载到 /ui，避免其中间件拦截根路径的自定义 API 路由
    import gradio as _gr
    app = _gr.mount_gradio_app(app, gradio_demo, path="/ui")

    import uvicorn
    uvicorn.run(app, host=host, port=port)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--server-port", type=int, default=7862)
    parser.add_argument("--server-name", type=str, default="127.0.0.1")
    args = parser.parse_args()
    _build_server(demo, host=args.server_name, port=args.server_port)
