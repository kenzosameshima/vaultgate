# Measuring the liveness check on people

How to find out whether the head-turn check
([ADR 0013](adr/0013-liveness-is-a-head-turn-challenge-scored-by-the-core.md)) accepts people
and refuses photos, on one camera. Nothing has been measured yet: until the owner accepts a
result of this protocol, the check stays `uncalibrated` and denies. The
[simulated evaluation](liveness-evaluation.md) does not replace it.

The tools never write an image, a video or an embedding, and never change the policy. What they
do write is personal data, is not encrypted, and stays under `data/calibration/`, which git
ignores: use a computer with an encrypted disk, and do not copy the directory.

## Before collecting

The owner decides, and writes down with the date:

- the acceptance criteria below, **before the first capture**. They are a proposal;
- who answers for the data and how participants reach them. Give it on paper, with the code;
- whether the consent texts at the end are enough. **They are not legal advice.** Measurements
  of faces are likely to be sensitive data under the LGPD.

### Proposed acceptance criteria (for the owner to approve)

Judged on the evaluation group only, for one set of limits, the shipped or the proposed:

| Captures | Criterion | Reason |
| --- | --- | --- |
| Genuine | at least 95 of 100 accepted, and at least 8 of 10 for every person | the interval of 95 of 100 is 88.8% to 97.8%; nobody is shut out |
| Flat print, hard cut, person after a photo | none of 80 accepted, each | the upper bound of none of 80 is 4.6% |
| Bent print, photos at angles, scrubbed video, matching video | none: report the rate | the check does not claim to stop them |

If a criterion fails, the check stays uncalibrated. Limits changed after looking at the
evaluation group need new people to be evaluated on.

### How many people and captures

No accepted attack does not mean that none would be. The upper end of the 95% interval says what
is still possible:

| None accepted out of | 10 | 20 | 35 | 80 | 381 |
| --- | --- | --- | --- | --- | --- |
| True rate may be up to | 27.8% | 16.1% | 9.9% | 4.6% | 1.0% |

- **20 people**, whom the tool shares out at random: 10 suggest limits and 10 others are for
  evaluating them. Add people in fours to keep the groups even.
- **10 genuine captures from each**: 100 per group.
- **8 captures of each of the 7 attacks for each person of the evaluation group**: 80 per
  attack. Attacks play no part in proposing limits, so nobody else is photographed.

Captures of one person resemble each other, so 80 captures from 10 people say less than 80
people would: if no photo of 10 people ever passes, up to 27.8% of people might still have one
that does. The report therefore shows every rate per person too. At about 30 s per capture,
760 captures take over 6 hours, without the preparation.

## 1. Set up

Use the camera, the place and the resolution of the door. Put the screen that shows the prompt
right next to the camera: the first frame must be frontal. Start one service in its own terminal,
the C++ one:

```sh
uv run tasks.py serve --config config/pipeline.yaml
```

or the Python one, `uv run python -m vaultgate.vision_service --source pipeline --config
config/pipeline.yaml`, for which `--service python` replaces `--service cpp` below.

The tools cannot tell a camera from a file, nor one service from the other: they report what
you name. Add `--simulated` to the check whenever no camera is involved.

## 2. Check the camera, with nobody in view

```sh
uv run python -m vaultgate.evaluation.calibration check --service cpp --camera "MODEL OF THE CAMERA"
```

Repeat it in the dimmest light planned, where cameras slow down, and with the other service to
compare them. Go on only if

- the rate reaches 10 frames per second. If not, slow turns are needed or people will be refused;
- no gap is over the limit;
- the first frames are not too fast to be new. If they are, the service sees the past.

## 3. Pilot, with one person

It tests the procedure, not the check. Keep it apart and delete it afterwards:

```sh
uv run python -m vaultgate.evaluation.calibration --store data/calibration-pilot check --service cpp --camera "MODEL OF THE CAMERA"
uv run python -m vaultgate.evaluation.calibration --store data/calibration-pilot join --language pt
uv run python -m vaultgate.evaluation.calibration --store data/calibration-pilot record CODE genuine --service cpp --distance normal --light even --glasses none --captures 5 --language pt
uv run python -m vaultgate.evaluation.calibration --store data/calibration-pilot analyse
uv run python -m vaultgate.evaluation.calibration --store data/calibration-pilot erase --all
```

If they are refused, look at the reasons and the limits in the report, and fix the light, the
distance, the prompt or the rate before calling anybody else. Do not touch the policy.

## 4. Collect

For each person, starting with the consent. **They read it and type the answer themselves.**

```sh
uv run python -m vaultgate.evaluation.calibration join --language pt
```

They write the code down; keep no list of names and codes. Then ten genuine captures: four like
the first command, two with `--light dim`, two with `--light backlit`, one with
`--distance near` and one with `--distance far`. `near` is about 40 cm, `normal` 60 cm and `far`
1 m. State the glasses they wear.

```sh
uv run python -m vaultgate.evaluation.calibration record CODE genuine --service cpp --distance normal --light even --glasses none --captures 4 --language pt
uv run python -m vaultgate.evaluation.calibration record CODE genuine --service cpp --distance normal --light dim --glasses none --captures 2 --language pt
```

`--language` is the one the turns are shown in, for whoever is at the camera. Use the one the door
will use (`vaultgate authenticate --language`): the words are the same, and captures made in one
language do not say how well the other is understood.

The capture starts as soon as the turns are shown. The tool does not say whether a capture would
be accepted, and none is repeated for looking bad. One that was interrupted or labelled wrongly is
dropped with its number, and the report counts it:

```sh
uv run python -m vaultgate.evaluation.calibration discard 12 interrupted
```

If the service fails, nothing is stored: note it and record again.

## 5. Attack

Only for the evaluation group (`join` shows it), and only after a second consent:

```sh
uv run python -m vaultgate.evaluation.calibration photos CODE --language pt
```

Materials show consenting participants only. Take one frontal photo, one at about 30 degrees to
each side, four more in between, and a video of slow turns to both sides. Keep them on one device
without a cloud backup.

| Kind | What to do when the turns are shown |
| --- | --- |
| `flat-print` | Turn a life-size print as the head would turn |
| `bent-print` | The same, bent around a vertical axis |
| `hard-cut` | On a screen, switch between the frontal photo and the one to the side asked |
| `angle-photos` | The same, going through all the photos in order |
| `scrubbed-video` | Drag the video back and forth to follow the turns |
| `matching-video` | Play a video of the turns asked. Film the 8 sequences once and pick the right one |
| `person-after-photo` | Show the frontal photo, turn your own head, show the photo again |

```sh
uv run python -m vaultgate.evaluation.calibration record CODE flat-print --service cpp --distance normal --light even --glasses none --captures 8 --language pt
uv run python -m vaultgate.evaluation.calibration record CODE person-after-photo --performer CODE2 --service cpp --distance normal --light even --glasses none --captures 8 --language pt
```

`CODE` is always the person shown. `CODE2` performs the last attack, must have joined too, and
must be of the same group. **Destroy the prints and delete the photos and videos as soon as the
attacks on that person are recorded.**

## 6. Erase, when anybody asks

```sh
uv run python -m vaultgate.evaluation.calibration erase CODE
```

It deletes the person, their captures, the attacks that show them and those they performed, and
the last report. Files are deleted, not overwritten, so backups and disk recovery are not covered:
another reason for an encrypted disk. Consent lasts 90 days; after that the tools refuse to
work until `erase --expired` is run.

## 7. Analyse

```sh
uv run python -m vaultgate.evaluation.calibration analyse
```

It writes `data/calibration/report.md`: acceptance with intervals, per person and by condition;
the reason of each refusal; the quantity behind each limit; and limits proposed from the first
group, evaluated on the second. It says where there is too little to conclude. Only totals are
in it, so it can be published once it no longer says "Do not publish".

The verdicts are those of the shipped scorer. Embeddings are not stored, so the check that one
person performed the whole capture is replayed from the similarity of each key frame to the
last one, and from whether the last one was the embedding matched against the vault: the scorer
uses nothing else of them.

## 8. Decide

1. Compare the evaluation group with the criteria written down before collecting.
2. If they are met, the owner changes the limits, the version and `status` in
   `config/policy.yaml`, in a reviewed change that includes the report. No tool does it.
3. Choose `liveness.challenge_turns` in the same change. It is not measured here: a video suits
   one challenge in 2 to the power of the turns, and the lockout decides how many can be tried.
4. Whatever the decision, delete the captures:

```sh
uv run python -m vaultgate.evaluation.calibration erase --all
```

## What a success would still not prove

- **Screens.** A video of the person passes by design (ADR 0013). Levels 2 and 3 stay closed.
- **Other cameras**, places, services or models. Change one and measure again.
- **People unlike the participants**, in age, skin tone, face coverings or height. Twenty
  volunteers are not a sample of the users.
- **People who cannot turn their head**, for whom this check is never passable: they need
  another way in.
- Masks, live deepfakes and a compromised vision service, none of which is attempted.
- A rate below 4.6% for an attack, or any attack done better than these were.

## Consent texts

Version 1. They are the ones the tool shows; changing one there means a new version, and consent
to the old one no longer counts. They are not legal advice.

### Captures, in Portuguese

```text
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

Por quanto tempo: no máximo 90 dias a partir de hoje, somente neste computador.

Como apagar: informe o seu código a qualquer momento, sem dar motivo. Tudo o que está sob ele
é apagado, junto com as capturas de ataques feitos com as suas fotos. Guarde o código: nada o
liga ao seu nome, então sem ele não conseguimos encontrar os seus dados. Totais já publicados
não podem ser recolhidos.
```

### Captures, in English

```text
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

For how long: 90 days from today at most, on this computer only.

How to erase it: give us your code at any time, without a reason. Everything under it is
deleted, with the captures of attacks made with your photos. Keep the code: nothing links it
to your name, so without it we cannot find your data. Totals already published cannot
be withdrawn.
```

### Photos for attacks, in Portuguese

```text
Este é um segundo pedido, separado. Você pode recusar e continuar participando.

Para testar ataques, tiraríamos fotos e um vídeo curto do seu rosto, imprimiríamos algumas ou
as mostraríamos em uma tela, e as seguraríamos diante da câmera. Este programa não as guarda:
nós as mantemos somente para os testes, não as mostramos a mais ninguém, e destruímos as
impressões e apagamos os arquivos assim que os ataques forem gravados, ou na hora, se você
pedir.

As capturas desses ataques ficam sob o seu código, com o mesmo conteúdo, finalidade, prazo e
forma de apagar das suas próprias capturas.
```

### Photos for attacks, in English

```text
This is a second, separate request. You may refuse it and still take part.

To test attacks we would take photos and a short video of your face, print some of them or
show them on a screen, and hold them in front of the camera. This program does not store
them: we keep them only for the tests, show them to nobody else, and destroy the prints and
delete the files as soon as the attacks are recorded, or at once if you ask.

Captures of these attacks are filed under your code, with the same content, purpose, time
limit and erasure as your own captures.
```
