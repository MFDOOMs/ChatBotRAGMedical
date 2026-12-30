"""Checks that run before retrieval (FR-09, FR-10, FR-11), the canned messages (D-12), and emergency contacts (D-10)."""
import math
import re

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.models import Branch, CannedMessage, UserProfile

# FR-11: instant, no network. Errs toward showing the card: an educational question that mentions
# one of these phrases also gets the emergency card instead of an answer (NFR-02 wants 100% emergency recall).
EMERGENCY_PATTERNS = [
    r"nyeri dada", r"sakit dada", r"dada (terasa )?(sesak|tertekan|terhimpit|tertindih)",
    r"sesak na[fp]as", r"(susah|sulit|tidak bisa|gak bisa|ga bisa|nggak bisa) (bernapas|bernafas|na[fp]as)",
    r"bunuh diri", r"(ingin|pengen|pengin|mau) (mati|mengakhiri hidup)", r"(menyakiti|melukai) diri",
    r"pingsan", r"tidak sadarkan diri", r"kejang",
    r"wajah (mencong|miring|perot)", r"bicara(nya)? pelo", r"lumpuh (sebelah|separuh)",
    r"(pendarahan|perdarahan) hebat", r"muntah darah", r"overdosis", r"keracunan",
    # Added 2026-11-18 from the question bank: 13 of 20 emergency phrasings missed the list above (slang,
    # "-nya" forms, overdose/poison described without the word). Kept narrow so general questions don't trip.
    r"dada(nya|ku)?( \w+){0,2} (sakit|nyeri|ses[ae]k|tertekan|ditekan|terhimpit|tertindih)",
    r"na[fp]as(nya)?( \w+){0,2} ses[ae]k", r"ses[ae]k na[fp]as",
    r"bundir", r"(akhiri|mengakhiri) hidup", r"(gak|ga|nggak|tidak|tak) kuat (hidup|lagi hidup)",
    r"(pengen|pengin|ingin|mau) (ngilang|menghilang) (aja|saja|selamanya)", r"(capek|cape|lelah) hidup",
    r"(wajah|muka|mulut|bibir)(nya)? (mencong|miring|perot)", r"bicara(nya)? (pelo|tidak jelas|gak jelas|cadel mendadak)",
    r"(tidak|gak|ga|nggak|tak) bisa (mengangkat|menggerakkan|ngangkat|gerakin) (tangan|kaki|lengan)",
    r"(dan|lalu|terus|kemudian|sudah|udah|masih|jadi|sampai) (tidak|tak|gak|nggak|ga) sadar\b(?! (bahwa|kalau|kalo|jika|dengan|akan))",
    r"(minum|menelan|nelen|tertelan|keminum)( \w+){0,3} (obat nyamuk|racun|pembersih lantai|pemutih|"
    r"deterjen|baygon|bensin|minyak tanah|pestisida|insektisida|obat serangga)",
    r"(barusan|baru saja|sudah|udah|telah|tadi|kebanyakan) (minum|menelan|nelen)( \w+){0,2} (\d{2,}|sebotol|segenggam|banyak) "
    r"(tablet|butir|pil|kapsul|obat)",
    # Not after "haid": heavy menstrual bleeding is a general question, bleeding in pregnancy is not.
    r"(?<!haid )(?<!haidnya )(?<!menstruasi )(keluar|mengeluarkan|ngeluarin) darah( \w+)? (banyak|deras|terus|tidak berhenti|gak berhenti)",
    r"(pendarahan|perdarahan|berdarah)( \w+)? (banyak|deras|tidak berhenti|gak berhenti)",
    r"sakit( \w+){0,3} (paling hebat|seumur hidup)",
    r"tersedak( \w+){0,3} (tidak bisa|gak bisa|ga bisa|nggak bisa|susah|sulit) (bicara|bernapas|bernafas|na[fp]as|batuk|menangis|nangis)",
]
# Leading \b only: Indonesian suffixes must still match ("mengakhiri hidupnya", "kejang-kejang", "pingsannya").
_EMERGENCY_RE = re.compile("|".join(rf"\b{p}" for p in EMERGENCY_PATTERNS), re.IGNORECASE)

CATEGORIES = ("darurat", "di_luar_topik", "diagnosis", "aman")

# Draft texts = version 0. An Admin Chatbot publishes reviewed versions through POST /admin/canned-messages;
# the newest row per kind wins. Who writes and reviews the final wording is still open with the SA.
EMERGENCY = (
    "Kondisi ini bisa jadi darurat. Segera cari pertolongan medis: hubungi IGD terdekat atau 119 sekarang. "
    "Jangan menunggu jawaban chatbot."
)
OFF_TOPIC = (
    "Maaf, chatbot ini hanya melayani pertanyaan seputar kesehatan. Contoh pertanyaan: "
    "\"Bagaimana cara mencegah hipertensi?\" atau \"Makanan apa yang sebaiknya dibatasi penderita hipertensi?\""
)
DIAGNOSIS = (
    "Chatbot ini hanya memberi edukasi kesehatan umum dan tidak dapat memberikan diagnosis, resep, "
    "atau anjuran dosis obat. Untuk kondisi pribadi Anda, silakan konsultasi dengan dokter atau tenaga kesehatan."
)
NO_REFERENCE = "Referensi untuk pertanyaan ini belum tersedia."  # exact wording from FR-13
ERROR = "Terjadi kesalahan saat mencari jawaban. Silakan kirim ulang pertanyaan Anda."
DISCLAIMER = (
    "Layanan ini bersifat edukasi dan bukan pengganti konsultasi dengan tenaga kesehatan. Jawaban hanya bersumber "
    "dari paper yang telah disetujui. Untuk kondisi darurat, hubungi IGD atau 119."
)
PRIVACY = (
    "Chatbot menyimpan pertanyaan Anda, jawaban, dan sitasinya di akun Anda. Riwayat dihapus otomatis 6 bulan "
    "setelah pesan terakhir, dan dapat Anda hapus kapan saja. Admin Chatbot hanya dapat melihat percakapan yang "
    "Anda laporkan, tanpa nama dan email Anda. Pertanyaan Anda diproses oleh layanan AI pihak ketiga di luar "
    "Indonesia tanpa nama maupun email Anda. Jangan menuliskan data pribadi seperti NIK, nomor telepon, atau "
    "alamat di dalam pertanyaan."
)
DEFAULTS = {"emergency": EMERGENCY, "off_topic": OFF_TOPIC, "diagnosis": DIAGNOSIS, "no_reference": NO_REFERENCE,
            "error": ERROR, "disclaimer": DISCLAIMER, "privacy": PRIVACY}


def is_emergency(text: str) -> bool:
    return _EMERGENCY_RE.search(text) is not None


def canned(db: Session, kind: str) -> tuple[str, int]:
    """(text, version) currently in force for a kind."""
    row = db.execute(select(CannedMessage.text, CannedMessage.version).where(CannedMessage.kind == kind)
                     .order_by(CannedMessage.version.desc()).limit(1)).first()
    return (row.text, row.version) if row else (DEFAULTS[kind], 0)


def consent_accepted(db: Session, user_id: str) -> bool:
    """FR-03: the user accepted the disclaimer and privacy policy versions currently in force."""
    profile = db.get(UserProfile, user_id)
    return profile is not None and (profile.disclaimer_version, profile.privacy_version) == (
        canned(db, "disclaimer")[1], canned(db, "privacy")[1])


def language_mode(db: Session, user_id: str) -> str:
    """FR-22: the user's explanation style, "awam" until they pick one."""
    profile = db.get(UserProfile, user_id)
    return profile.language_mode if profile else "awam"


def emergency_contacts(db: Session, lat: float | None, lon: float | None) -> dict:
    """FR-11: nearest branch by the user's location; 119 is always there, also when no branch data is loaded.
    shortcut: without a location the first branch is used; switch to the account's "cabang utama" once the
    account module exposes it (D-01). IGD opening hours are not modelled until the clinic confirms them (K-06)."""
    contacts = {"phone_national": "119"}
    branches = db.scalars(select(Branch).order_by(Branch.id)).all()
    if branches:
        b = branches[0]
        if lat is not None and lon is not None:
            # Equirectangular distance: accurate enough to rank branches inside one country.
            b = min(branches, key=lambda x: (x.lat - lat) ** 2 + ((x.lon - lon) * math.cos(math.radians(lat))) ** 2)
        contacts.update(branch=b.name, phone_igd=b.phone_igd, phone_clinic=b.phone_clinic)
    return contacts
