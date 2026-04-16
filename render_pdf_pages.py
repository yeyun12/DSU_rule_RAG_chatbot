from pathlib import Path
import fitz  # PyMuPDF

PDF_PATH = "data/school_rules.pdf"
OUTPUT_DIR = "data/page_images"

# 확대 배율: 2.0 정도면 화면용으로 충분히 선명
ZOOM_X = 2.0
ZOOM_Y = 2.0


def main():
    pdf_file = Path(PDF_PATH)
    if not pdf_file.exists():
        raise FileNotFoundError(f"PDF 파일을 찾을 수 없습니다: {PDF_PATH}")

    output_dir = Path(OUTPUT_DIR)
    output_dir.mkdir(parents=True, exist_ok=True)

    doc = fitz.open(PDF_PATH)
    matrix = fitz.Matrix(ZOOM_X, ZOOM_Y)

    for i, page in enumerate(doc):
        pix = page.get_pixmap(matrix=matrix, alpha=False)
        output_path = output_dir / f"page_{i + 1}.png"
        pix.save(str(output_path))
        print(f"저장 완료: {output_path}")

    print(f"\n총 {len(doc)}개 페이지 이미지 저장 완료")


if __name__ == "__main__":
    main()