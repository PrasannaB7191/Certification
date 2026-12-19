"""Generate the assignment report PDF using only the Python standard library."""

from pathlib import Path
import struct
import zlib


OUTPUT = Path(__file__).with_name("report.pdf")
SCREENSHOT = Path(__file__).with_name("app_screenshot.png")


def escape_pdf(text: str) -> str:
    safe = text.encode("ascii", "replace").decode("ascii")
    return safe.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def text_command(text: str, x: int, y: int, size: int = 12) -> str:
    return (
        f"BT /F1 {size} Tf {x} {y} Td "
        f"({escape_pdf(text)}) Tj ET\n"
    )


def box_command(x: int, y: int, width: int, height: int) -> str:
    return f"{x} {y} {width} {height} re S\n"


def line_command(x1: int, y1: int, x2: int, y2: int) -> str:
    return f"{x1} {y1} m {x2} {y2} l S\n"


def read_png_rgb(path: Path) -> tuple[int, int, bytes]:
    data = path.read_bytes()
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError(f"{path.name} is not a PNG image.")

    width = height = bit_depth = color_type = interlace = None
    compressed_rows = []
    offset = 8
    while offset < len(data):
        length = struct.unpack(">I", data[offset : offset + 4])[0]
        chunk_type = data[offset + 4 : offset + 8]
        chunk = data[offset + 8 : offset + 8 + length]
        offset += length + 12
        if chunk_type == b"IHDR":
            width, height, bit_depth, color_type, compression, filtering, interlace = (
                struct.unpack(">IIBBBBB", chunk)
            )
            if compression != 0 or filtering != 0:
                raise ValueError("Unsupported PNG compression or filter method.")
        elif chunk_type == b"IDAT":
            compressed_rows.append(chunk)
        elif chunk_type == b"IEND":
            break

    if bit_depth != 8 or color_type != 2 or interlace != 0:
        raise ValueError("The report screenshot must be a non-interlaced 8-bit RGB PNG.")

    bytes_per_pixel = 3
    stride = width * bytes_per_pixel
    scanlines = zlib.decompress(b"".join(compressed_rows))
    pixels = bytearray()
    previous = bytearray(stride)
    position = 0
    for _ in range(height):
        filter_type = scanlines[position]
        position += 1
        encoded = scanlines[position : position + stride]
        position += stride
        row = bytearray(stride)
        for index, value in enumerate(encoded):
            left = row[index - bytes_per_pixel] if index >= bytes_per_pixel else 0
            above = previous[index]
            upper_left = (
                previous[index - bytes_per_pixel] if index >= bytes_per_pixel else 0
            )
            if filter_type == 0:
                predictor = 0
            elif filter_type == 1:
                predictor = left
            elif filter_type == 2:
                predictor = above
            elif filter_type == 3:
                predictor = (left + above) // 2
            elif filter_type == 4:
                base = left + above - upper_left
                distances = (
                    abs(base - left),
                    abs(base - above),
                    abs(base - upper_left),
                )
                predictor = (left, above, upper_left)[distances.index(min(distances))]
            else:
                raise ValueError(f"Unsupported PNG row filter: {filter_type}")
            row[index] = (value + predictor) & 255
        pixels.extend(row)
        previous = row
    return width, height, zlib.compress(bytes(pixels))


def make_pages(image_width: int, image_height: int) -> list[str]:
    pages = []
    overview = ""
    overview += text_command("AI-Powered Chatbot", 54, 735, 24)
    overview += text_command("Final Capstone Project | LangChain + LLM", 54, 704, 14)
    overview += text_command("Project overview", 54, 658, 17)
    overview += text_command("Objective: build an interactive assistant that accepts", 54, 628)
    overview += text_command("natural-language prompts and maintains a short conversation.", 54, 610)
    overview += text_command("Problem: basic chat interfaces lack instruction-aware responses", 54, 578)
    overview += text_command("and context across turns. This project connects a LangChain", 54, 560)
    overview += text_command("message pipeline to an OpenAI chat model.", 54, 542)
    overview += text_command("Deliverables and outcomes", 54, 500, 17)
    overview += text_command("- Streamlit chat UI with conversation history and reset action.", 66, 470)
    overview += text_command("- Shared chatbot module with system prompt and input checks.", 66, 450)
    overview += text_command("- Offline deterministic tests; live API is optional.", 66, 430)
    overview += text_command("- Notebook explains implementation and evaluation.", 66, 410)
    overview += text_command("Model: gpt-4o-mini by default (configurable via OPENAI_MODEL).", 54, 365)
    overview += text_command("An API key and provider access are needed for live answers.", 54, 345)
    overview += text_command("No live model quality or latency measurements are claimed.", 54, 325)
    pages.append(overview)

    architecture = text_command("Architecture and workflow", 54, 735, 22)
    architecture += box_command(50, 575, 140, 70)
    architecture += text_command("User", 105, 615, 14)
    architecture += text_command("Streamlit UI", 80, 590)
    architecture += box_command(235, 575, 150, 70)
    architecture += text_command("Chatbot service", 255, 615, 13)
    architecture += text_command("LangChain messages", 246, 590)
    architecture += box_command(430, 575, 135, 70)
    architecture += text_command("OpenAI API", 460, 615, 13)
    architecture += text_command("Chat model", 468, 590)
    architecture += line_command(190, 610, 235, 610)
    architecture += text_command("prompt + history", 186, 625, 8)
    architecture += line_command(385, 610, 430, 610)
    architecture += text_command("model request", 389, 625, 8)
    architecture += text_command("Request/response flow", 54, 525, 16)
    architecture += text_command("1. User sends a message from the Streamlit chat input.", 66, 495)
    architecture += text_command("2. App builds at most eight prior user/assistant turns.", 66, 475)
    architecture += text_command("3. Chatbot adds a system instruction and current prompt.", 66, 455)
    architecture += text_command("4. ChatOpenAI invokes the configured model; response is shown.", 66, 435)
    architecture += text_command("5. The successful turn is retained in Streamlit session state.", 66, 415)
    architecture += text_command("The API key is read from the local environment or .env file;", 54, 370)
    architecture += text_command("it must not be committed or placed in notebook source.", 54, 350)
    architecture += text_command("Provider errors are displayed to the user; no fallback answer", 54, 320)
    architecture += text_command("is fabricated when a request fails.", 54, 302)
    pages.append(architecture)

    evaluation = text_command("Evaluation and app screenshot", 54, 735, 22)
    scale = min(460 / image_width, 310 / image_height)
    image_draw_width = int(image_width * scale)
    image_draw_height = int(image_height * scale)
    image_x = (612 - image_draw_width) // 2
    image_y = 385
    evaluation += (
        f"q {image_draw_width} 0 0 {image_draw_height} {image_x} {image_y} cm "
        "/Im1 Do Q\n"
    )
    evaluation += text_command(
        "Screenshot captured from the local Streamlit app; no live answer shown.",
        74,
        368,
        9,
    )
    evaluation += text_command("Offline evaluation", 54, 330, 16)
    evaluation += text_command("The included unittest suite uses a fake model and checks:", 66, 303)
    evaluation += text_command("- System/current prompt and prior-turn message construction.", 66, 283)
    evaluation += text_command("- Empty prompt rejection without an LLM invocation.", 66, 263)
    evaluation += text_command("- History truncation to the eight most recent turns.", 66, 243)
    evaluation += text_command("- Empty model response rejection.", 66, 223)
    evaluation += text_command("Tests are reproducible locally; live factual quality requires", 54, 180)
    evaluation += text_command("separate human review and was not measured for this report.", 54, 162)
    pages.append(evaluation)

    future = text_command("Challenges and future improvements", 54, 735, 22)
    future += text_command("Challenges and limitations", 54, 685, 16)
    future += text_command("- Live answers depend on network, account access, and API quota.", 66, 655)
    future += text_command("- LLM output can be inaccurate; users should verify important facts.", 66, 635)
    future += text_command("- Conversation history is session-scoped, not persistent storage.", 66, 615)
    future += text_command("- Prompts are sent to the configured model provider.", 66, 595)
    future += text_command("Future improvements", 54, 545, 16)
    future += text_command("- Add retrieval-augmented generation over approved documents.", 66, 515)
    future += text_command("- Add citations, source-grounding, and quality evaluation.", 66, 495)
    future += text_command("- Add authentication, rate limiting, and usage monitoring.", 66, 475)
    future += text_command("- Support additional model providers and persistent chat history.", 66, 455)
    future += text_command("Run offline tests: python -m unittest discover -s tests -v", 54, 385)
    future += text_command("Run app: streamlit run app.py (configure OPENAI_API_KEY first)", 54, 365)
    future += text_command("This report describes implementation artifacts and test design;", 54, 315)
    future += text_command("it does not assert unrun test results or fabricated live metrics.", 54, 295)
    pages.append(future)
    return pages


def write_pdf(path: Path) -> None:
    image_width, image_height, image_data = read_png_rgb(SCREENSHOT)
    streams = make_pages(image_width, image_height)
    objects: list[bytes] = []

    def add_object(value: bytes) -> int:
        objects.append(value)
        return len(objects)

    catalog_id = add_object(b"<< /Type /Catalog /Pages 2 0 R >>")
    pages_id = add_object(b"<< /Type /Pages /Kids [PAGE_KIDS] /Count PAGE_COUNT >>")
    font_id = add_object(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
    image_id = add_object(
        f"<< /Type /XObject /Subtype /Image /Width {image_width} "
        f"/Height {image_height} /ColorSpace /DeviceRGB /BitsPerComponent 8 "
        f"/Filter /FlateDecode /Length {len(image_data)} >>\nstream\n".encode("ascii")
        + image_data
        + b"\nendstream"
    )
    page_ids = []
    for stream in streams:
        stream_bytes = stream.encode("ascii")
        content_id = add_object(
            b"<< /Length "
            + str(len(stream_bytes)).encode("ascii")
            + b" >>\nstream\n"
            + stream_bytes
            + b"endstream"
        )
        page_id = add_object(
            f"<< /Type /Page /Parent {pages_id} 0 R /MediaBox [0 0 612 792] "
            f"/Resources << /Font << /F1 {font_id} 0 R >> "
            f"/XObject << /Im1 {image_id} 0 R >> >> "
            f"/Contents {content_id} 0 R >>".encode("ascii")
        )
        page_ids.append(page_id)
    objects[pages_id - 1] = (
        f"<< /Type /Pages /Kids [{' '.join(f'{item} 0 R' for item in page_ids)}] "
        f"/Count {len(page_ids)} >>".encode("ascii")
    )

    document = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
    offsets = [0]
    for number, body in enumerate(objects, start=1):
        offsets.append(len(document))
        document.extend(f"{number} 0 obj\n".encode("ascii"))
        document.extend(body)
        document.extend(b"\nendobj\n")
    xref_offset = len(document)
    document.extend(f"xref\n0 {len(objects) + 1}\n".encode("ascii"))
    document.extend(b"0000000000 65535 f \n")
    for offset in offsets[1:]:
        document.extend(f"{offset:010d} 00000 n \n".encode("ascii"))
    document.extend(
        f"trailer\n<< /Size {len(objects) + 1} /Root {catalog_id} 0 R >>\n"
        f"startxref\n{xref_offset}\n%%EOF\n".encode("ascii")
    )
    path.write_bytes(document)


if __name__ == "__main__":
    write_pdf(OUTPUT)
    print(f"Generated {OUTPUT}")
