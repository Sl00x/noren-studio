#!/usr/bin/env python3
"""LoRA step 1: build the NØREN self-distillation dataset (generate + curate)."""

import glob
import sys
import time
from pathlib import Path

try:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
except Exception:
    pass

from noren.config import settings
from noren.engines.acestep_engine import ACEStepEngine
from noren.lyrics.providers import OllamaProvider
from noren.lora import DatasetSpec, curate_and_write, generate_candidates
from noren.persona import ensure_noren

SPECS = [
    DatasetSpec("nuit", "[Verse]\nIl est trois heures, la ville a baissé la voix\nJe marche seul sur les quais, je parle encore à toi\n[Chorus]\nMême la nuit, tu restes près de moi\n", bpm=76),
    DatasetSpec("pluie", "[Verse]\nLa pluie tombe sur le périph, j'ai mis ton vieux pull\nLes phares dessinent ton visage dans la buée\n[Chorus]\nEt je fume une dernière pour deux\n", bpm=78),
    DatasetSpec("telephone", "[Verse]\nTon numéro je l'efface, mais mes doigts le connaissent\nTrois heures du mat je raccroche avant que ça sonne\n[Chorus]\nJe garde le silence comme une promesse\n", bpm=74),
    DatasetSpec("photos", "[Verse]\nY a nos photos qui dorment au fond du téléphone\nJe les regarde en boucle quand l'appart est trop grand\n[Chorus]\nEt le café refroidit, personne\n", bpm=80),
    DatasetSpec("metro", "[Verse]\nDernier métro, je compte les stations sans toi\nLes gens rentrent chez eux, moi je rentre vers rien\n[Chorus]\nLa ville s'éteint, je reste en chemin\n", bpm=77),
    DatasetSpec("hiver", "[Verse]\nL'hiver s'installe dans la chambre et dans ma voix\nJ'ai gardé ton écharpe, elle sent plus rien de toi\n[Chorus]\nMais je la serre quand il fait froid\n", bpm=72),
    DatasetSpec("insomnie", "[Verse]\nJe dors plus, je compte les fissures au plafond\nLe matin arrive mais j'ai pas tourné la page\n[Chorus]\nJe t'écris des mots que j'enverrai jamais\n", bpm=75),
    DatasetSpec("lettre", "[Verse]\nJ'ai écrit une lettre, je l'ai jamais postée\nLes mots sont trop lourds, l'encre a séché\n[Chorus]\nJe te dis au revoir à voix basse\n", bpm=79),
]


def main() -> None:
    settings.ensure_dirs()
    persona = ensure_noren()
    print(f"Persona {persona.name} | model {persona.generation.dit_model} "
          f"steps {persona.generation.inference_steps} sampler {persona.generation.sampler}")
    OllamaProvider(settings.ollama_host, settings.ollama_model).stop_model()

    work = settings.tracks_dir / "lora_candidates"
    engine = ACEStepEngine(dit_model=persona.generation.dit_model)
    t0 = time.time()
    cands = generate_candidates(engine, persona, SPECS, work, duration_s=24.0)
    print(f"\nGenerated {len(cands)} candidates in {time.time()-t0:.1f}s")
    engine.unload()

    # NØREN-identity profile from prior male NØREN tracks (exclude female control + vocals)
    prof = []
    for d in ["persona_noren", "quality_sft"]:
        prof += [p for p in glob.glob(str(settings.tracks_dir / d / "*.wav")) if ".vocals." not in p]
    mem = settings.tracks_dir / "Meme_la_nuit_full.wav"
    if mem.exists():
        prof.append(str(mem))

    dataset_dir = settings.data_dir / "lora" / "noren_dataset"
    print(f"\nCurating by voice-identity against {len(prof)} profile tracks...")
    res = curate_and_write(cands, dataset_dir, prof, keep_top=12, min_score=0.80)
    print(f"\nKept {res['kept']}/{res['total']} -> {res['dataset_dir']}")
    print(f"dataset.json: {res['dataset_json']}")
    for m in res["manifest"]:
        print(f"  {m['stem']}  voiceid={m['voiceid']}  bpm={m['bpm']} key={m['keyscale']}")


if __name__ == "__main__":
    main()
