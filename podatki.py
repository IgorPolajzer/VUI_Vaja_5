from __future__ import annotations

from pathlib import Path
import warnings

import numpy as np
import pandas as pd

BAZA = Path(__file__).resolve().parent / "baza.xlsx"

STEP_ORDER = [
    "Zbiranje zahtev",
    "Načrtovanje funkcionalnosti",
    "UX prototip",
    "Razvoj funkcionalnosti",
    "Pregled kode",
    "QA",
    "Odprava napak",
    "Nalaganje na testno okolje",
    "Končno testiranje",
]

ROLE_LABELS = {
    "Vodja": "Vodja projekta",
    "Stranka": "Stranka",
    "Razvijalci": "Razvijalci",
    "Oblikovalec": "Oblikovalec",
    "Senior": "Višji razvijalec",
    "QA": "Inženir QA",
    "Vzdrževalci": "Vzdrževalci",
}
ROLE_ORDER = list(ROLE_LABELS.values())

ROLE_GROUP = {
    "Vodja projekta": "Poslovne",
    "Stranka": "Poslovne",
    "Razvijalci": "Izvedbene",
    "Oblikovalec": "Izvedbene",
    "Višji razvijalec": "Izvedbene",
    "Inženir QA": "Izvedbene",
    "Vzdrževalci": "Izvedbene",
}

ACTIVITY_LABELS = {"VA": "VA", "NNVA": "NNVA", "NVA": "NVA"}
ACTIVITY_ORDER = ["VA", "NNVA", "NVA"]

PHASE_ORDER = ["Zgodnja faza", "Izvajanje", "Zaključna faza"]
WAITING_LEVEL_ORDER = ["Brez", "Zmerno", "Visoko"]

SCENARIOS = {
    11: "Razvijalec zboli med razvojem",
    12: "Stranka v krizi, neodzivna",
    13: "Inženir QA odsoten",
    14: "Nujen hotfix",
    15: "Velik, kompleksen projekt",
    16: "Višji razvijalec na dopustu -> pregled kode zakasni",
    17: "Nerazumljive zahteve, veliko predelave",
    18: "Izpad infrastrukture / testno okolje nedostopno",
    19: "Oblikovalec zamenjan sredi projekta",
    20: "Izkušena ekipa, gladka izvedba",
    21: "Varnostni incident / nujen varnostni pregled",
}

SOURCE_TO_NAME = {
    "Iteracija": "iteration",
    "Št.": "step_no",
    "Korak": "step",
    "Vloga (kdo)": "role",
    "Trajanje (h)": "duration",
    "Cakanje (h)": "waiting",
    "Tip aktivnosti (VA/NVA)": "activity_type",
    "Napake (st)": "errors",
}

# Številske spremenljivke, ki jih standardiziramo (z-vrednosti) za standardizirane β.
STANDARDIZE = ["duration", "waiting", "errors", "log_duration", "log_waiting"]

# Opis spremenljivk za poglavje 1 (Priprava podatkov).
VARIABLES = pd.DataFrame(
    [
        ("iteration", "celo število", "-", "Zaporedna številka iteracije (projekta)", "ID / skupina"),
        ("step_no", "celo število", "-", "Zaporedna številka koraka v procesu (1–9)", "pomožna"),
        ("step", "kategorična", "-", "Ime koraka v procesu", "pomožna"),
        ("role", "kategorična", "-", "Vloga, ki izvaja korak", "X"),
        ("role_group", "binarna", "-", "Poslovne (vodja, stranka) / Izvedbene vloge", "X"),
        ("phase", "ordinalna", "-", "Faza procesa: zgodnja (1–3), izvajanje (4–6), zaključna (7–9)", "X"),
        ("activity_type", "kategorična", "-", "VA = dodana vrednost, NNVA = potrebna nedodana, NVA = nedodana vrednost", "X"),
        ("duration", "zvezna", "h", "Čas aktivnega dela na koraku", "X"),
        ("log_duration", "zvezna", "log(h+1)", "Logaritmirano trajanje (zmanjša asimetrijo)", "X"),
        ("errors", "števna", "št.", "Število napak, odkritih na koraku", "X / Y"),
        ("waiting", "zvezna", "h", "Čas čakanja pred/med korakom (čista izguba – muda)", "Y"),
        ("log_waiting", "zvezna", "log(h+1)", "Logaritmirano čakanje – ciljna spremenljivka linearnih modelov", "Y (linearna)"),
        ("total", "zvezna", "h", "Skupni pretočni čas koraka = duration + waiting", "pomožna"),
        ("has_errors_bin", "binarna", "0/1", "1 = na koraku je vsaj ena napaka", "Y (logistična)"),
        ("waiting_level", "ordinalna", "-", "Brez / Zmerno (≤25 % časa) / Visoko (>25 % časa) čakanja", "Y (ordinalna)"),
    ],
    columns=["Spremenljivka", "Tip", "Enota", "Pomen v procesu", "Vloga v modelih"],
).set_index("Spremenljivka")


def load_data(path: Path | str = BAZA) -> pd.DataFrame:
    """Prebere bazo, preimenuje stolpce, preveri vrednosti in nastavi tipe."""
    path = Path(path)
    raw = pd.read_excel(path, sheet_name="List1", header=0)

    missing = [c for c in SOURCE_TO_NAME if c not in raw.columns]
    if missing:
        raise ValueError(f"V {path.name} manjkajo stolpci: {missing}")

    # Samo izvorni stolpci; stranske tabele v Excelu (npr. 'Trajanje (h).1') izpustimo.
    df = raw[list(SOURCE_TO_NAME)].rename(columns=SOURCE_TO_NAME)

    for col in ("iteration", "step_no", "duration", "waiting", "errors"):
        df[col] = pd.to_numeric(df[col], errors="coerce")

    n_before = len(df)
    df = df.dropna(subset=["iteration", "step_no", "duration", "waiting", "errors"]).copy()
    n_dropped = n_before - len(df)

    df["iteration"] = df["iteration"].astype(int)
    df["step_no"] = df["step_no"].astype(int)
    for col in ("duration", "waiting", "errors"):
        df[col] = df[col].astype(float)

    for col, allowed in (("step", STEP_ORDER), ("role", ROLE_LABELS), ("activity_type", ACTIVITY_LABELS)):
        df[col] = df[col].astype(str).str.strip()
        unknown = sorted(set(df[col]) - set(allowed))
        if unknown:
            raise ValueError(f"Neznane vrednosti v stolpcu '{col}': {unknown}")

    df["role"] = df["role"].map(ROLE_LABELS)
    df["activity_type"] = df["activity_type"].map(ACTIVITY_LABELS)

    df["step"] = pd.Categorical(df["step"], categories=STEP_ORDER, ordered=True)
    df["role"] = pd.Categorical(df["role"], categories=ROLE_ORDER)
    df["activity_type"] = pd.Categorical(df["activity_type"], categories=ACTIVITY_ORDER)
    df["scenario"] = df["iteration"].map(SCENARIOS).fillna("Osnovni scenarij (iteracije 1–10)")

    duplicates = int(df.duplicated(subset=["iteration", "step_no"]).sum())
    if duplicates:
        warnings.warn(f"{duplicates} podvojenih vrstic (iteracija, korak)", stacklevel=2)
    if n_dropped:
        warnings.warn(f"{n_dropped} vrstic izpuščenih zaradi manjkajočih vrednosti", stacklevel=2)

    df = df.sort_values(["iteration", "step_no"]).reset_index(drop=True)
    df.attrs["n_dropped_rows"] = n_dropped
    df.attrs["n_duplicates"] = duplicates
    return df


def add_derived_variables(df: pd.DataFrame) -> pd.DataFrame:
    """Doda spremenljivke za modele: transformacije, binarne/ordinalne Y, z-vrednosti."""
    out = df.copy()

    out["total"] = out["duration"] + out["waiting"]

    # Logaritmiranje: čakanje in trajanje sta desno asimetrična, čakanje ima veliko ničel.
    out["log_duration"] = np.log1p(out["duration"])
    out["log_waiting"] = np.log1p(out["waiting"])

    # Binarne Y (0/1 – statsmodels logit zahteva številsko ciljno spremenljivko).
    out["has_errors_bin"] = (out["errors"] > 0).astype(int)
    out["has_waiting_bin"] = (out["waiting"] > 0).astype(int)

    # Ordinalna Y: delež čakanja v skupnem času koraka.
    share = np.where(out["total"] > 0, out["waiting"] / out["total"], 0.0)
    out["waiting_share"] = share
    out["waiting_level"] = pd.Categorical(
        np.select([share <= 0, share <= 0.25], ["Brez", "Zmerno"], default="Visoko"),
        categories=WAITING_LEVEL_ORDER,
        ordered=True,
    )

    out["phase"] = pd.Categorical(
        np.select([out["step_no"] <= 3, out["step_no"] <= 6], PHASE_ORDER[:2], default=PHASE_ORDER[2]),
        categories=PHASE_ORDER,
        ordered=True,
    )
    out["role_group"] = pd.Categorical(
        out["role"].astype(str).map(ROLE_GROUP), categories=["Poslovne", "Izvedbene"]
    )

    # Standardizirane (z) spremenljivke -> standardizirani β so neposredno primerljivi.
    for col in STANDARDIZE:
        out[f"z_{col}"] = (out[col] - out[col].mean()) / out[col].std(ddof=1)

    return out


def get_data(path: Path | str = BAZA) -> pd.DataFrame:
    """Naloži bazo in doda vse izpeljane spremenljivke (glavna vstopna točka)."""
    return add_derived_variables(load_data(path))


def validate_data(df: pd.DataFrame) -> pd.Series:
    """Povzetek preverjanja kakovosti podatkov."""
    per_iter = df.groupby("iteration", observed=True).size()
    return pd.Series(
        {
            "Število vrstic": len(df),
            "Število iteracij": df["iteration"].nunique(),
            "Korakov na iteracijo (min–max)": f"{per_iter.min()}–{per_iter.max()}",
            "Manjkajoče vrednosti": int(df[["duration", "waiting", "errors"]].isna().sum().sum()),
            "Podvojene (iteracija, korak)": int(df.duplicated(subset=["iteration", "step_no"]).sum()),
            "Negativna trajanja": int((df["duration"] < 0).sum()),
            "Negativna čakanja": int((df["waiting"] < 0).sum()),
            "Negativno št. napak": int((df["errors"] < 0).sum()),
        },
        name="Vrednost",
    )


def target_balance(df: pd.DataFrame) -> dict[str, pd.Series]:
    """Porazdelitev ciljnih spremenljivk za logistično in ordinalno regresijo."""
    return {
        "has_errors_bin": df["has_errors_bin"].value_counts().sort_index(),
        "waiting_level": df["waiting_level"].value_counts().reindex(WAITING_LEVEL_ORDER),
    }


if __name__ == "__main__":
    pd.set_option("display.width", 200)
    data = get_data()
    print(validate_data(data).to_string(), "\n")
    print(data.head().to_string(), "\n")
    print(data[["duration", "waiting", "errors", "log_duration", "log_waiting"]].describe().round(2).to_string(), "\n")
    for name, counts in target_balance(data).items():
        print(name, counts.to_dict())
