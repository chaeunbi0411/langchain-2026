"""Render lecture diagrams locally for Slack file uploads."""

import io
import os
from pathlib import Path
import textwrap

from PIL import Image, ImageDraw, ImageFont


def render_diagram(diagram: str, *, transformer: bool = False) -> bytes:
    fonts = Path(os.getenv("WINDIR", "C:/Windows")) / "Fonts"
    font = ImageFont.truetype(str(fonts / "malgun.ttf"), 25)
    bold = ImageFont.truetype(str(fonts / "malgunbd.ttf"), 32)
    if transformer:
        lanes = [
            ("인코더 스택 × N", ["원문 임베딩 + 위치 정보", "멀티헤드 셀프 어텐션 → Add & Norm",
                           "피드포워드 → Add & Norm", "원문 문맥 벡터"]),
            ("디코더 스택 × N", ["이전 출력 임베딩 + 위치 정보", "마스크드 셀프 어텐션 → Add & Norm",
                           "크로스 어텐션 → Add & Norm", "피드포워드 → Add & Norm", "선형층 + 소프트맥스 → 다음 토큰"]),
        ]
    else:
        steps = [
            line.strip(" \t-→↓│")
            for line in diagram.splitlines()
            if line.strip(" \t-→↓│")
        ]
        if len(steps) <= 1:
            steps = [item.strip() for item in diagram.replace("↓", "→").replace("->", "→").split("→") if item.strip()]
        if len(steps) < 2:
            raise ValueError("A diagram requires at least two labelled elements")
        lanes = [("구조와 처리 흐름", steps[:10])]
    columns = len(lanes)
    width = 1180 if columns == 2 else 900
    margin = 36
    gap = 104
    col_width = (width - 2 * margin - gap * (columns - 1)) // columns
    wrapped = [
        [textwrap.wrap(step, width=22 if columns == 2 else 38) for step in steps]
        for _, steps in lanes
    ]
    box_height = max(69, 24 + 35 * max(len(lines) for lane in wrapped for lines in lane))
    pitch = box_height + 30
    height = 135 + pitch * max(map(len, wrapped)) + (44 if transformer else 0)
    image = Image.new("RGB", (width, height), "#f4f7fc")
    draw = ImageDraw.Draw(image)
    draw.text((width // 2, 30), "Transformer 층 구조" if transformer else "개념 구조도",
              font=bold, fill="#142339", anchor="mt")
    top = 126
    for index, ((title, _), lane) in enumerate(zip(lanes, wrapped)):
        left = margin + index * (col_width + gap)
        center = left + col_width // 2
        draw.text((center, 92), title, font=font, fill="#263c62", anchor="mm")
        for row, lines in enumerate(lane):
            y = top + row * pitch
            draw.rounded_rectangle((left, y, left + col_width, y + box_height), radius=13,
                                   fill=("#e0edff", "#e3f5ee")[index], outline="#94abc9", width=2)
            draw.multiline_text((center, y + box_height // 2), "\n".join(lines),
                                font=font, fill="#142339", anchor="mm", align="center", spacing=5)
            if row + 1 < len(lane):
                end = y + pitch
                draw.line((center, y + box_height, center, end - 4), fill="#365d90", width=3)
                draw.polygon([(center, end - 3), (center - 6, end - 13), (center + 6, end - 13)], fill="#365d90")
    if transformer:
        x = margin + col_width
        y_from = top + 3 * pitch + box_height // 2
        y_to = top + 2 * pitch + box_height // 2
        draw.line([(x, y_from), (x + gap // 2, y_from), (x + gap // 2, y_to),
                   (x + gap - 8, y_to)], fill="#9a4a14", width=4)
        draw.polygon([(x + gap, y_to), (x + gap - 12, y_to - 7), (x + gap - 12, y_to + 7)], fill="#9a4a14")
        draw.text((width // 2, height - 25), "주황색 화살표는 인코더 출력이 디코더의 K·V로 전달되는 연결이에요.",
                  font=font, fill="#783814", anchor="mb")
    output = io.BytesIO()
    image.save(output, format="PNG")
    return output.getvalue()
