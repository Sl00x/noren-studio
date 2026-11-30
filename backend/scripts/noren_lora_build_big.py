#!/usr/bin/env python3
"""LoRA v2 step 1: build a LARGER NØREN dataset (20 clips @ 32s -> keep best 16)."""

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

V = lambda t, l, b: DatasetSpec(t, l, bpm=b)
SPECS = [
    V("nuit", "[Verse]\nIl est trois heures, la ville a baissé la voix\nJe marche seul sur les quais, je parle encore à toi\nLes réverbères clignotent comme des adieux\n[Chorus]\nMême la nuit, tu restes près de moi\nMême la nuit, je cherche ta voix\n", 76),
    V("pluie", "[Verse]\nLa pluie tombe sur le périph, j'ai mis ton vieux pull\nLes phares dessinent ton visage dans la buée\nJe roule sans but, la radio grésille\n[Chorus]\nEt je fume une dernière pour deux\nDans le silence, je t'espère encore\n", 78),
    V("telephone", "[Verse]\nTon numéro je l'efface, mais mes doigts le connaissent\nTrois heures du mat je raccroche avant que ça sonne\nL'écran s'éteint, la chambre est trop grande\n[Chorus]\nJe garde le silence comme une promesse\n", 74),
    V("photos", "[Verse]\nY a nos photos qui dorment au fond du téléphone\nJe les regarde en boucle quand l'appart est trop grand\nLe café refroidit, personne pour le boire\n[Chorus]\nEt je t'invente des réponses\n", 80),
    V("metro", "[Verse]\nDernier métro, je compte les stations sans toi\nLes gens rentrent chez eux, moi je rentre vers rien\nLe quai se vide, l'écho prend toute la place\n[Chorus]\nLa ville s'éteint, je reste en chemin\n", 77),
    V("hiver", "[Verse]\nL'hiver s'installe dans la chambre et dans ma voix\nJ'ai gardé ton écharpe, elle sent plus rien de toi\nLe givre écrit nos noms sur la fenêtre\n[Chorus]\nMais je la serre quand il fait froid\n", 72),
    V("insomnie", "[Verse]\nJe dors plus, je compte les fissures au plafond\nLe matin arrive mais j'ai pas tourné la page\nMon cœur fait du bruit dans le trop grand silence\n[Chorus]\nJe t'écris des mots que j'enverrai jamais\n", 75),
    V("lettre", "[Verse]\nJ'ai écrit une lettre, je l'ai jamais postée\nLes mots sont trop lourds, l'encre a séché\nJe plie le papier comme on range un regret\n[Chorus]\nJe te dis au revoir à voix basse\n", 79),
    V("bar", "[Verse]\nLe bar ferme ses portes, je finis mon verre seul\nLe barman connaît mon histoire par cœur\nLes néons s'éteignent un à un dehors\n[Chorus]\nEt je rentre avec ton fantôme\n", 73),
    V("gare", "[Verse]\nSur le quai de la gare j'ai cru voir ton manteau\nLe train est parti sans moi, comme d'habitude\nJe reste là, les mains vides et le cœur lourd\n[Chorus]\nTu pars encore dans ma tête\n", 76),
    V("appart", "[Verse]\nL'appartement résonne, t'as pris la moitié des murs\nLes cadres laissent des carrés plus clairs\nJe parle tout seul pour combler le vide\n[Chorus]\nEt le vide me répond pas\n", 78),
    V("cigarette", "[Verse]\nSur le balcon je fume, Paris dort sous la brume\nTa chanson préférée joue encore dans ma tête\nLa cendre tombe comme les jours sans toi\n[Chorus]\nJe m'accroche à ce qui reste\n", 74),
    V("miroir", "[Verse]\nJe croise mon reflet, j'ai tes cernes maintenant\nLe miroir se souvient de nos matins tranquilles\nJe me parle comme si c'était à toi\n[Chorus]\nEt le silence me ressemble\n", 77),
    V("saison", "[Verse]\nLes saisons ont tourné mais moi je suis resté\nAu coin de cette rue où tu m'as embrassé\nLes feuilles mortes connaissent mon chagrin\n[Chorus]\nJe t'attends sans plus y croire\n", 72),
    V("voiture", "[Verse]\nDans la bagnole la nuit, tes mains sur le volant\nUn souvenir en boucle, un virage, un éclat de rire\nLa route file et moi je reste coincé là\n[Chorus]\nDans ce moment qui s'efface\n", 80),
    V("reve", "[Verse]\nCette nuit t'es revenue, tu souriais encore\nAu réveil le lit est froid, j'ai parlé dans le vide\nLe jour se lève et reprend ce qu'il m'a prêté\n[Chorus]\nJe retourne dormir pour toi\n", 75),
    V("pont", "[Verse]\nSous le pont de pierre la Seine garde nos secrets\nJ'y jette mes promesses, elles coulent avec le courant\nLes péniches passent, indifférentes au reste\n[Chorus]\nEt je reste au bord de nous\n", 76),
    V("hiver2", "[Verse]\nDécembre me retrouve avec la même blessure\nLes guirlandes brillent pour des gens qui s'aiment\nMoi je marche à contre-sens des rires\n[Chorus]\nL'hiver connaît mon prénom\n", 73),
    V("voix", "[Verse]\nJ'ai gardé ton vocal, je l'écoute en silence\nTa voix remplit la pièce puis me laisse plus seul\nTrois secondes de toi contre des heures de manque\n[Chorus]\nRejoue, rejoue, encore une fois\n", 78),
    V("aube", "[Verse]\nL'aube se glisse grise entre les immeubles\nJ'ai pas fermé l'œil, j'ai écrit jusqu'au bout\nLe café du coin rallume ses lumières\n[Chorus]\nEt la ville repart sans nous\n", 74),
]


def main() -> None:
    import os
    settings.ensure_dirs()
    persona = ensure_noren()
    OllamaProvider(settings.ollama_host, settings.ollama_model).stop_model()

    model = os.environ.get("NOREN_DS_MODEL", persona.generation.dit_model)
    offload = os.environ.get("NOREN_DS_OFFLOAD", "0") == "1"
    dur = float(os.environ.get("NOREN_DS_DUR", "32"))
    keep = int(os.environ.get("NOREN_DS_KEEP", "16"))
    out_name = os.environ.get("NOREN_DS_OUT", "noren_dataset_v2")
    cand_name = os.environ.get("NOREN_DS_CAND", "lora_candidates_v2")
    print(f"dataset build: model={model} offload={offload} dur={dur} keep={keep} -> {out_name}")

    work = settings.tracks_dir / cand_name
    # NOTE: generate with the TARGET base model and NO LoRA (caption-only NØREN) so
    # the dataset carries that model's clean voice; the LoRA then learns the identity.
    engine = ACEStepEngine(dit_model=model, offload_to_cpu=offload)
    t0 = time.time()
    cands = generate_candidates(engine, persona, SPECS, work, duration_s=dur)
    print(f"\nGenerated {len(cands)} candidates in {time.time()-t0:.1f}s")
    engine.unload()

    prof = []
    for d in ["persona_noren", "quality_sft", "lora_candidates"]:
        prof += [p for p in glob.glob(str(settings.tracks_dir / d / "*.wav")) if ".vocals." not in p]
    mem = settings.tracks_dir / "Meme_la_nuit_full.wav"
    if mem.exists():
        prof.append(str(mem))

    dataset_dir = settings.data_dir / "lora" / out_name
    print(f"\nCurating against {len(prof)} profile tracks (keep best {keep})...")
    res = curate_and_write(cands, dataset_dir, prof, keep_top=keep, min_score=0.80)
    print(f"\nKept {res['kept']}/{res['total']} -> {res['dataset_dir']}")
    for m in res["manifest"]:
        print(f"  {m['stem']}  voiceid={m['voiceid']}  bpm={m['bpm']} key={m['keyscale']}")


if __name__ == "__main__":
    main()
