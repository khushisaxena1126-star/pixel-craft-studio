import sys
from PySide6.QtWidgets import QApplication
from UI import PhotoEditor


def main():
    app = QApplication(sys.argv)
    window = PhotoEditor()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()