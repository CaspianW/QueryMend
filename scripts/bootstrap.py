"""Download the pinned official package without putting benchmark data in Git."""
import hashlib
from pathlib import Path
import subprocess
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[1]
URL = 'https://xudongwu-0.github.io/courses/dase7506/mp3/downloads/MP3_SQL_student_package.zip'
SHA256 = '406d69507ccf955a53b35db1c1368bd7452565ebd928b47d0f6161fe35b99a61'


def main():
    destination = ROOT / 'vendor'
    if (destination / 'MP3_SQL_student_package').exists():
        raise SystemExit('Official package already exists; will not overwrite it. Run check_data instead.')
    with tempfile.TemporaryDirectory() as temporary:
        archive = Path(temporary) / 'starter.zip'
        subprocess.run(['curl', '--fail', '--location', '--retry', '3', '--max-time', '600',
                        '--output', str(archive), URL], check=True)
        actual = hashlib.sha256(archive.read_bytes()).hexdigest()
        if actual != SHA256:
            raise SystemExit(f'Official archive changed: expected {SHA256}, got {actual}. Review before updating.')
        with zipfile.ZipFile(archive) as zipped:
            for item in zipped.infolist():
                if not (destination / item.filename).resolve().is_relative_to(destination.resolve()):
                    raise ValueError('Unsafe archive path')
            zipped.extractall(destination)
    print('Official package downloaded, SHA-256 verified, extracted into vendor/.')


if __name__ == '__main__':
    main()
