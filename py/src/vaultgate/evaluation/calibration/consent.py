"""What a participant is told and must agree to before anything is recorded.

A change to a text needs a new ``VERSION``: consent given to another version does not count.
The texts are repeated in docs/liveness-calibration.md, and a test holds the two equal.
They are not legal advice.
"""

from typing import Literal

from vaultgate.issuing import Language

VERSION = 1
# How long captures may be used and kept, counted from the consent.
RETENTION_DAYS = 90

type Topic = Literal["captures", "photos"]
CAPTURES: Topic = "captures"
PHOTOS: Topic = "photos"

# What the person types to agree, in full.
YES: dict[Language, str] = {"pt": "sim", "en": "yes"}

_TEXTS: dict[tuple[Topic, Language], str] = {
    (CAPTURES, "en"): f"""\
We are measuring a check that tells a person from a photo by asking for head turns.
Taking part is voluntary, for adults only, and you may stop at any moment.

What is stored, for each capture: the position of your face and of five points on it (eyes,
nose, corners of the mouth) in every frame, the times of the frames, the number of faces,
the quality of the image, how alike the key frames are to the last one (a number each), the
turns you were asked for, and the distance, the light and whether you wear glasses. It is
filed under a random code, with the time you agreed and the version of this text.
What is never stored: images, video, the numeric description of your face used to
recognise you, or your name.

Why: only to choose and to test the limits of this check. Totals may be published, never
your captures or your code.

For how long: {RETENTION_DAYS} days from today at most, on this computer only.

How to erase it: give us your code at any time, without a reason. Everything under it is
deleted, with the captures of attacks made with your photos. Keep the code: nothing links it
to your name, so without it we cannot find your data. Totals already published cannot
be withdrawn.""",
    (CAPTURES, "pt"): f"""\
Estamos medindo uma verificação que distingue uma pessoa de uma foto pedindo que ela vire a
cabeça. A participação é voluntária, só para maiores de 18 anos, e você pode parar a qualquer
momento.

O que é guardado, em cada captura: a posição do seu rosto e de cinco pontos dele (olhos,
nariz, cantos da boca) em cada quadro, os tempos dos quadros, o número de rostos, a
qualidade da imagem, o quanto os quadros principais se parecem com o último (um número para
cada um), os movimentos pedidos, e a distância, a luz e se você usa óculos. Tudo fica sob um
código aleatório, com a hora em que você concordou e a versão deste texto.
O que nunca é guardado: imagens, vídeo, a descrição numérica do seu rosto usada para
reconhecer você, ou o seu nome.

Para quê: somente para escolher e testar os limites desta verificação. Totais podem ser
publicados; as suas capturas e o seu código, nunca.

Por quanto tempo: no máximo {RETENTION_DAYS} dias a partir de hoje, somente neste computador.

Como apagar: informe o seu código a qualquer momento, sem dar motivo. Tudo o que está sob ele
é apagado, junto com as capturas de ataques feitos com as suas fotos. Guarde o código: nada o
liga ao seu nome, então sem ele não conseguimos encontrar os seus dados. Totais já publicados
não podem ser recolhidos.""",
    (PHOTOS, "en"): """\
This is a second, separate request. You may refuse it and still take part.

To test attacks we would take photos and a short video of your face, print some of them or
show them on a screen, and hold them in front of the camera. This program does not store
them: we keep them only for the tests, show them to nobody else, and destroy the prints and
delete the files as soon as the attacks are recorded, or at once if you ask.

Captures of these attacks are filed under your code, with the same content, purpose, time
limit and erasure as your own captures.""",
    (PHOTOS, "pt"): """\
Este é um segundo pedido, separado. Você pode recusar e continuar participando.

Para testar ataques, tiraríamos fotos e um vídeo curto do seu rosto, imprimiríamos algumas ou
as mostraríamos em uma tela, e as seguraríamos diante da câmera. Este programa não as guarda:
nós as mantemos somente para os testes, não as mostramos a mais ninguém, e destruímos as
impressões e apagamos os arquivos assim que os ataques forem gravados, ou na hora, se você
pedir.

As capturas desses ataques ficam sob o seu código, com o mesmo conteúdo, finalidade, prazo e
forma de apagar das suas próprias capturas.""",
}


def text(topic: Topic, language: Language) -> str:
    return _TEXTS[topic, language]


def version(topic: Topic, language: Language) -> str:
    return f"{topic}-{VERSION}-{language}"


def topic_of(stored: str) -> Topic | None:
    """What a stored consent covers, or ``None`` if it was given to another version."""
    for topic, language in _TEXTS:
        if stored == version(topic, language):
            return topic
    return None
