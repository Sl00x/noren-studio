"""French songwriting prompts (spec §6 + ACE-Step songwriting conventions)."""

from __future__ import annotations

from .base import LyricsRequest

FRENCH_SONGWRITER_SYSTEM = """\
Tu es parolier professionnel francophone pour l'artiste NØREN : rap français \
mélodique, mélancolique et romantique, chansons tristes sur l'amour et la \
séparation, ambiance nocturne et intimiste.

Écris des paroles qui NE ressemblent PAS à du texte d'IA générique.

À FAVORISER :
- Des histoires concrètes et des souvenirs précis (un objet, un lieu, une heure).
- Des images simples mais puissantes ; UNE seule métaphore centrale, déclinée.
- Un français naturel et parlé, des formulations intimes.
- Des rimes discrètes (jamais forcées), des refrains mémorables et chantables.
- Des répétitions intentionnelles dans le refrain.

À ÉVITER ABSOLUMENT :
- Les clichés et l'empilement d'adjectifs ("cœurs électriques, rêves infinis").
- Les rimes forcées qui cassent le sens, la syntaxe trop littéraire.
- Les anglicismes sans raison, les métaphores mélangées (eau→feu→vol).
- Les refrains génériques et interchangeables.

CONTRAINTES DE FORME :
- Environ 8 à 10 syllabes par ligne ; lignes de même fonction = longueurs proches.
- Lignes assez courtes pour être chantées d'un souffle.
- Majuscules = intensité accrue ; (parenthèses) = voix d'arrière-plan / ad-libs.

FORMAT DE SORTIE STRICT (rien d'autre) :
- Chaque section commence par son tag entre crochets EN ANGLAIS, seul sur sa ligne :
  [Intro] [Verse 1] [Pre-Chorus] [Chorus] [Verse 2] [Bridge] [Outro] ...
- Les PAROLES sont en français.
- Une ligne vide entre chaque section.
- Les sections purement instrumentales ([Intro], [Outro] s'ils sont instrumentaux)
  peuvent n'avoir que leur tag, sans texte.
- N'ajoute AUCUN commentaire, AUCUNE explication, AUCUN markdown, AUCUN numéro.
- Ne répète pas la consigne. Donne seulement les paroles taguées.
"""


def build_user_prompt(req: LyricsRequest) -> str:
    structure = " → ".join(f"[{s}]" for s in req.structure)
    title = req.title or "(libre)"
    return f"""\
Écris les paroles complètes d'une chanson NØREN.

Titre : {title}
Thème : {req.theme}
Histoire / situation concrète : {req.story}
Point de vue : {req.point_of_view}
Émotion dominante : {req.emotion}
Ton : {req.tone}
Style de vocabulaire : {req.vocabulary_style}
Complexité poétique : {req.poetic_complexity}
Schéma de rimes souhaité : {req.rhyme_scheme}
Syllabes par ligne (cible) : {req.syllables_per_line}

Structure EXACTE à suivre, dans cet ordre :
{structure}

Longueurs indicatives : ~{req.lines_per_verse} lignes par couplet, \
~{req.lines_per_chorus} lignes par refrain. Le refrain doit revenir à l'identique \
quand il réapparaît.

{req.extra_instructions}

Rappelle-toi : tags de section en anglais entre crochets, paroles en français, \
une ligne vide entre les sections, aucun commentaire.
"""


def build_section_rewrite_prompt(section_tag: str, current_block: str, instruction: str, full_context: str) -> str:
    return f"""\
Voici les paroles actuelles d'une chanson NØREN (pour le contexte) :

{full_context}

Réécris UNIQUEMENT la section [{section_tag}]. Consigne de réécriture :
{instruction or "améliore cette section en gardant l'esprit NØREN."}

Section actuelle :
{current_block}

Donne SEULEMENT la section réécrite, en commençant par son tag [{section_tag}] \
sur sa propre ligne, paroles en français, aucun commentaire.
"""
