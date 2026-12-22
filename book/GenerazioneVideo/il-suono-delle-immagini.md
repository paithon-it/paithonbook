---
titolo_ricerca: "Audio e video generati insieme: sincronia e flussi accoppiati"
descrizione: "Come si genera il suono insieme alle immagini: due orologi da
  accordare, tre schemi (cascata, due flussi accoppiati, flusso unico), la RoPE
  scalata, l'adaLN incrociato e la guida a due termini."
---
# Il suono delle immagini

Se vedi una porta chiudersi e il colpo arriva un attimo dopo, te ne accorgi
anche senza saper dire di quanto. Uno sfasamento fra immagine e suono si può
avvertire già quando è di appena 25 millisecondi {cite}`cheng2025mmaudio`, un
intervallo più breve di un fotogramma: a 24 fotogrammi al secondo un fotogramma
dura 41,7 millisecondi. D'altra parte, un video senza suono sembra finto.

Un generatore che modella soltanto i fotogrammi produce un filmato muto, e per
aggiungere il suono non basta affiancargli un secondo generatore che lavori per
conto suo. L'audio ha un latente distinto, cioè un'altra rappresentazione
compressa su cui il generatore lavora, ottenuta da un altro autoencoder e con un
altro passo nel tempo. La corrispondenza fra suono e immagini, inoltre, si
giudica in millisecondi, mentre un passo del latente video dura centinaia di
millisecondi. I due flussi devono quindi comunicare pur seguendo due orologi
diversi, e i sistemi che descrivono la propria architettura risolvono il
problema in tre modi.

## Due orologi e un orecchio esigente

Consideriamo prima il video. Un {doc}`autoencoder video
</GenerazioneVideo/comprimere-il-tempo>` che comprime il tempo di un fattore
$c_t$ e codifica da solo il primo fotogramma riduce un video a un latente di
$F'$ fotogrammi: il primo fotogramma latente riassume un solo fotogramma del
video, ciascuno dei successivi un gruppo di tanti fotogrammi quanto vale il
fattore di compressione. In formula, $F' = 1 + (F-1)/c_t$. Il latente ha quindi
$r_v$ fotogrammi al secondo, cioè la frequenza del video divisa per $c_t$: 6 al
secondo per un video a 24 fotogrammi al secondo con $c_t = 4$.

Dove non c'è un autoencoder, $r_v$ è la frequenza dei token visivi, cioè dei
vettori prodotti dall'encoder visivo. In MMAudio i token visivi sono 8 al
secondo, uno per ogni fotogramma analizzato da un encoder di tipo {doc}`CLIP
</VisioneLinguaggio/allineare-due-spazi>`, una rete addestrata ad associare
immagini e didascalie.

Il latente audio nasce da un altro autoencoder, che lavora sulla forma d'onda o
su uno {doc}`spettrogramma mel </Audio/dal-suono-alle-feature>` (la mappa che
indica, istante per istante, quanta energia c'è in ogni banda di frequenza).
Anche il latente audio è una sequenza di token, $r_a$ al secondo. Sull'asse del
tempo il fotogramma latente $i$ cade all'incirca all'istante $i/r_v$, e il token
audio $j$ all'istante $j/r_a$.

Il calcolo dei due orologi confronta la soglia di 25 millisecondi con il passo
di quattro sistemi. Per LTX-2 il report non dichiara di quanto l'autoencoder
video comprima il tempo, e il calcolo assume il fattore 8 di LTX-Video
{cite}`hacohen2024ltx`, il modello di cui il report dichiara di riprendere
l'impostazione e lo spazio latente. L'ultima parte del calcolo riguarda Ovi, in
cui 121 fotogrammi a 24 al secondo (5,04 secondi) vanno allineati con i token
dell'audio, che l'articolo conta su 5 secondi esatti a 16 kHz, cioè a
sedicimila campioni al secondo {cite}`low2025ovi`; le stesse operazioni si
ripetono poi su clip più lunghi.

```python
# Due orologi: frequenza dei token video (r_v) e audio (r_a), al secondo
soglia_ms = 25.0    # sfasamento che si puo' avvertire (MMAudio)
fotogramma_ms = 1000 / 24
print(f"un fotogramma a 24 fps dura {fotogramma_ms:.1f} ms; "
      f"la soglia e' {soglia_ms / fotogramma_ms:.2f} fotogrammi")

sistemi = {                           # nome: (r_v, r_a)
    "MMAudio": (8.0, 31.25),          # CLIP a 8 fps; latente audio a 31,25/s
    "Ovi": (24 / 4, 16000 / 512),     # VAE video 4x nel tempo; audio 16 kHz/512
    "LTX-2": (24 / 8, 25.0),          # 8x nel tempo: ipotesi, da LTX-Video
    "MiniMax H3": (24 / 4, 40.0),     # VAE video 4x; audio 40 token/s a canale
}
print(f"{'':11s}{'r_v':>6s}{'r_a':>7s}{'passo v':>10s}{'passo a':>9s}"
      f"{'25 ms in v':>12s}{'r_a/r_v':>9s}")
for nome, (rv, ra) in sistemi.items():
    print(f"{nome:11s}{rv:6.2f}{ra:7.2f}{1000 / rv:8.0f} ms{1000 / ra:6.0f} ms"
          f"{soglia_ms * rv / 1000:12.2f}{ra / rv:9.2f}")

# Ovi: 121 fotogrammi (5,04 s); il primo fotogramma latente sta da solo
rv, ra = sistemi["Ovi"]
lat_video = 1 + (121 - 1) // 4
tok_audio = -(-16000 * 5 // 512)      # 16 kHz x 5 s / 512 = 156,25, cioe' 157
s_conteggi = lat_video / tok_audio    # la scala che Ovi adotta
s_tassi = rv / ra                     # la scala dei soli tassi
print(f"Ovi: {lat_video} latenti video, {tok_audio} token audio "
      f"({tok_audio / lat_video:.2f} per latente)")
print(f"scala {lat_video}/{tok_audio} = {s_conteggi:.4f}, r_v/r_a = "
      f"{s_tassi:.4f}, scarto relativo {s_conteggi / s_tassi - 1:.1%}")
j = tok_audio - 1                     # indice dell'ultimo token audio
scarto_ms = j * (s_conteggi - s_tassi) / rv * 1000
print(f"token {j}: posizione video {j * s_conteggi:.2f} contro "
      f"{j * s_tassi:.2f}, cioe' {scarto_ms:.0f} ms")

# la stessa regola su clip piu' lunghi, con la scala ricalcolata su ciascuno
print(f"un latente video dura {1000 / rv:.0f} ms")
for durata in (5, 10, 20, 60):
    n_lat = 1 + (24 * durata) // 4    # 24 x durata + 1 fotogrammi
    n_tok = -(-16000 * durata // 512)
    scala = n_lat / n_tok
    scarto_ms = (n_tok - 1) * (scala - s_tassi) / rv * 1000
    print(f"{durata:3d} s: {n_lat:3d} latenti, {n_tok:4d} token, scarto "
          f"relativo {scala / s_tassi - 1:5.1%}, in fondo {scarto_ms:.0f} ms")

# MMAudio: le frequenze del flusso visivo scalate di 31,25/8
s = 31.25 / 8
print("MMAudio: scala", round(s, 3), "-> posizioni",
      [round(k * s, 2) for k in range(4)])
```

```text
un fotogramma a 24 fps dura 41.7 ms; la soglia e' 0.60 fotogrammi
              r_v    r_a   passo v  passo a  25 ms in v  r_a/r_v
MMAudio      8.00  31.25     125 ms    32 ms        0.20     3.91
Ovi          6.00  31.25     167 ms    32 ms        0.15     5.21
LTX-2        3.00  25.00     333 ms    40 ms        0.07     8.33
MiniMax H3   6.00  40.00     167 ms    25 ms        0.15     6.67
Ovi: 31 latenti video, 157 token audio (5.06 per latente)
scala 31/157 = 0.1975, r_v/r_a = 0.1920, scarto relativo 2.8%
token 156: posizione video 30.80 contro 29.95, cioe' 142 ms
un latente video dura 167 ms
  5 s:  31 latenti,  157 token, scarto relativo  2.8%, in fondo 142 ms
 10 s:  61 latenti,  313 token, scarto relativo  1.5%, in fondo 150 ms
 20 s: 121 latenti,  625 token, scarto relativo  0.8%, in fondo 166 ms
 60 s: 361 latenti, 1875 token, scarto relativo  0.3%, in fondo 167 ms
MMAudio: scala 3.906 -> posizioni [0.0, 3.91, 7.81, 11.72]
```

`````{tab} Elementare

Per accordare immagini e suono, un montatore cinematografico usa due strisce di
carta, una per il filmato e una per la colonna sonora. Su ciascuna ci sono delle
tacche, ma le due strisce non hanno lo stesso passo: su quella delle immagini
c'è una tacca ogni terzo di secondo, su quella del suono ce ne sono venticinque
al secondo (numeri dell'ordine di quelli dei sistemi reali). Così la tacca 9
delle immagini e la tacca 75 del suono portano numeri diversi, eppure cadono
nello stesso istante, a tre secondi dall'inizio. Il numero di una tacca, quindi,
non basta a dire in quale istante ci si trova. Serve un righello comune su cui
appoggiare tutte e due le strisce, e il rapporto fra i due passi (otto tacche e
un terzo di suono per ogni tacca di immagini) è il fattore con cui si passa da
una striscia all'altra.

La parte difficile viene dall'orecchio, che può accorgersi di uno scarto anche
di un quarantesimo di secondo, più breve di una tacca di suono (un
venticinquesimo) e molto più breve di una tacca di immagini (un terzo). Per
questo non basta far coincidere le tacche: fra una tacca e la successiva il
colpo della porta deve cadere nel punto giusto, e il righello non può dirlo. Lo
dice soltanto ciò che la striscia porta scritto in quel tratto.

Il righello, inoltre, si può tracciare in due modi ragionevoli. Nel primo si
misura in secondi, e ogni tacca delle immagini vale un terzo di secondo, ogni
tacca del suono un venticinquesimo. Nel secondo si stendono le due strisce in
modo che comincino e finiscano insieme, e se ne divide la lunghezza in parti
uguali. Finché tutte le tacche hanno la stessa durata, i due modi danno lo
stesso righello.

Nei sistemi reali, però, la prima tacca delle immagini copre meno tempo delle
altre, e il secondo modo la conta come intera. Per questo i due righelli si
separano poco a poco: all'inizio coincidono, e in fondo alla striscia distano
circa una tacca di immagini, cioè un terzo di secondo, molto più di quanto
l'orecchio tolleri. Su un filmato più lungo il distacco finale non cresce,
perché la tacca contata in più è sempre una sola e si distribuisce su tutta la
striscia. Quale dei due modi sia giusto dipende da dove cade ciascuna immagine
dentro il tempo che la sua tacca riassume, e chi ha preparato le strisce non lo
dice.

`````

`````{tab} Superiore

Consideriamo un latente video di $F'$ fotogrammi e un latente audio di $J$ token
che coprono lo stesso intervallo, di $F'/r_v \approx J/r_a$ secondi. Il
passaggio fra l'indice $i$ di un fotogramma e l'indice $j$ di un token avviene
sull'asse comune del tempo, dove il fotogramma $i$ sta a $i/r_v$ secondi e il
token $j$ a $j/r_a$. Il rapporto $r_a/r_v$ dà il numero di token audio per
fotogramma latente (in MMAudio, per fotogramma di CLIP): vale 3,91 per MMAudio,
5,21 per Ovi, 8,33 per LTX-2, sotto l'ipotesi della compressione temporale 8×, e
6,67 per MiniMax H3.

Il confronto con la soglia di 25 ms mostra che nessuna griglia è più fine
dell'orecchio. Il passo audio va da 25 a 40 ms, e nel caso migliore è pari alla
soglia; il passo video va da 125 a 333 ms, e 25 ms corrispondono a una frazione
fra 0,07 e 0,20 di un fotogramma latente. Dal calcolo, e non dalle fonti, si
deducono allora due conseguenze. La posizione nella griglia può fissare
soltanto l'accoppiamento (quale token audio guarda quale fotogramma); la
precisione al di sotto del passo deve stare nel contenuto dei latenti, cioè in
ciò che ciascun token codifica dell'istante esatto all'interno della propria
finestra.

La corrispondenza si rompe se la scala è sbagliata. Se per convertire l'indice
in tempo si usa una frequenza $\hat r$ invece della frequenza vera $r$, un token
all'indice $j$ risulta spostato di $j\,(1/\hat r - 1/r)$ secondi. Lo spostamento
è proporzionale a $j$: è nullo all'inizio del clip e massimo in fondo.

Ovi ne offre un caso concreto. L'articolo scala le posizioni audio di
$31/157 = 0{,}1975$, cioè del rapporto fra i conteggi, in modo che i 157 token
audio occupino le stesse 31 posizioni dei fotogrammi latenti. Il rapporto fra le
frequenze, $r_v/r_a = 0{,}1920$, è più piccolo del 2,8%, soprattutto a causa del
«+1» del primo fotogramma latente, che riassume un fotogramma solo invece di
quattro. Sull'ultimo token audio, di indice 156, le due scale danno le posizioni
video 30,80 e 29,95: un disaccordo di 142 ms, più di cinque volte la soglia.

Il disaccordo ha la forma di un errore di scala, ma nasce da un latente in più:
i fotogrammi latenti sono uno in più di quanti ne darebbe la sola frequenza,
$F' \approx 1 + (r_v/r_a)\,J$, e quindi la scala dei conteggi vale
$F'/J \approx r_v/r_a + 1/J$. Sull'ultimo token, di indice $J - 1$, il termine
in più sposta la posizione di $(J-1)/J$, cioè di circa un fotogramma latente,
pari a circa $1/r_v$ secondi (167 ms in Ovi), qualunque sia $J$.

Se la regola dei conteggi si applicasse a clip più lunghi di quelli di Ovi,
ricalcolando la scala su ciascuno, lo scarto relativo calerebbe come $1/J$, cioè
come l'inverso della durata, mentre lo scarto in fondo al clip resterebbe di
circa un latente: 142, 150, 166 e 167 ms a 5, 10, 20 e 60 s. Lo scarto
crescerebbe con la durata soltanto se si riusasse su un clip lungo la scala
calcolata su uno corto, un uso che l'articolo non descrive.

Quale delle due scale rispecchi meglio il tempo dipende dalla posizione di
ciascun latente all'interno dei fotogrammi che riassume, e l'articolo non lo
discute. Il calcolo mostra quanto pesa la scelta, ma non dice quale sia quella
giusta.

`````

## Tre schemi per far parlare i due flussi

Video, audio e testo sono tipi diversi di dato, che prendono il nome di
**modalità** (*modality*). Indichiamo con $\mathbf{x}_{\text{v}}$ e
$\mathbf{x}_{\text{a}}$ il latente video e il latente audio: il pedice dice di
quale modalità si tratta. I sistemi che dichiarano il proprio meccanismo si
dividono in tre famiglie, secondo ciò che modellano e il modo in cui i due
flussi comunicano.

Nella **cascata** il video è già pronto, e il generatore produce soltanto
l'audio osservandolo, cioè stima la distribuzione condizionata
$p(\mathbf{x}_{\text{a}} \mid \mathbf{x}_{\text{v}})$. È lo schema di MMAudio
{cite}`cheng2025mmaudio` e di Movie Gen Audio {cite}`polyak2024movie`.

Nei **flussi accoppiati** i due latenti vengono generati insieme, ciascuno da un
proprio denoiser, cioè dalla rete che a ogni passo della {doc}`diffusione
</ModelliDiffusione/come-funziona>` toglie una parte del rumore. Ogni denoiser è
una pila di blocchi {doc}`Transformer </Transformers/architettura>`, detta
**torre**, e in ogni blocco un’{doc}`attenzione </Transformers/attenzione>`
incrociata nei due versi mette in comunicazione le due torri: ogni token di un
flusso raccoglie informazione dai token dell'altro, pesando ciascuno secondo
quanto gli è pertinente. È lo schema di Ovi {cite}`low2025ovi` e di LTX-2
{cite}`hacohen2026ltx2`.

Nel **flusso unico** (*single-stream*) testo, video e audio sono impacchettati
in una sola sequenza, che attraversa un solo Transformer con gli stessi
parametri per tutte le modalità; è lo schema di
MiniMax H3 {cite}`minimax2026h3`. Le ultime due famiglie modellano la
distribuzione congiunta $p(\mathbf{x}_{\text{v}}, \mathbf{x}_{\text{a}})$, e in
queste il video può cambiare in funzione dell'audio che viene generato insieme.

Le fonti su Veo 3, un sistema chiuso, dichiarano che la diffusione agisce
congiuntamente sui latenti dell'audio, che si sviluppano nel tempo, e su quelli
del video, che si sviluppano nello spazio e nel tempo; ciascun latente è
prodotto da un proprio autoencoder, e il denoiser è basato su un Transformer
{cite}`deepmind2025veo,deepmind2025veomodelcard`. Una diffusione congiunta
esclude la cascata. Le fonti però non dicono se i due latenti passino per due
torri o per una sola, né quali siano i fattori di compressione dei due
autoencoder, l'obiettivo dell'addestramento e il numero di passi.

```{figure} ../figures/video-tre-schemi-audio.svg
:name: fig-video-tre-schemi-audio
:alt: "Tre schemi per generare audio e video insieme. A, in cascata, con i numeri di MMAudio: il video è un dato; le sue feature visive (CLIP a 8 fotogrammi al secondo e feature di sincronia a 24) entrano in un denoiser che genera solo il latente audio, a 31,25 al secondo, poi il decoder del VAE e il vocoder producono l'audio; la freccia va in un senso solo e il video non cambia. B, due flussi accoppiati: un flusso video e un flusso audio partono ciascuno dal proprio rumore e a ogni blocco si guardano con attenzione incrociata nei due versi, usando la posizione nel tempo e non quella nello spazio. C, un flusso unico: testo, video e audio sono impacchettati in una sola sequenza che attraversa un unico Transformer a un solo flusso, con parametri di attenzione e FFN comuni a tutte le modalità; escono i latenti video e i latenti audio, e le modalità si distinguono soltanto all'ingresso, all'uscita e nella modulazione adaLN."
:width: 100%

I tre schemi: in cascata il video è un ingresso e non cambia (i numeri sono
quelli di MMAudio); con due flussi accoppiati le due torri si guardano a ogni
blocco; con un flusso unico tutte le modalità attraversano gli stessi parametri.
```

La {numref}`fig-video-tre-schemi-audio` distingue i tre schemi per due aspetti:
il verso delle frecce e la posizione dei parametri. Nello schema A la freccia va
dal video all'audio e mai in senso inverso; nello schema B va nei due versi, ma
ogni modalità ha il proprio denoiser; nello schema C i denoiser non sono più
due, e le modalità si distinguono soltanto all'ingresso, all'uscita e nella
modulazione.

## Dal video al suono: la cascata

In MMAudio il denoiser lavora soltanto sul latente audio e riceve tre sequenze
in ingresso: le feature visive, il testo e il latente audio rumoroso. Movie Gen
Audio fa lo stesso con un modello molto più grande, ma fornisce il video al
denoiser in un altro modo. In entrambi i casi la sincronia dipende da due
scelte: il modo in cui le due sequenze vengono allineate nel tempo, e il
meccanismo con cui la feature visiva di un istante raggiunge il token audio
dello stesso istante.

`````{tab} Elementare

Un rumorista guarda un film già girato e ne costruisce i suoni: i passi, la
porta, il vento. Non può cambiare il film, e il suo lavoro è una conversazione a
senso unico, in cui lui guarda e risponde. Sul tavolo ha tre cose (il film, il
copione con le descrizioni e i propri appunti) e le consulta tutte e tre
insieme, non una dopo l'altra.

Per tenere gli appunti al passo con il film, li scrive su un nastro graduato in
secondi, dove il secondo tre del film e il secondo tre degli appunti stanno
nello stesso punto. Questo vale anche se il film gli arriva riassunto in otto
immagini al secondo, mentre il nastro degli appunti ha più di trenta tacche al
secondo: una scala di quasi quattro a uno.

Il nastro graduato, da solo, non basta. Se il rumorista si facesse un'idea
generale del film e poi inventasse i suoni, otterrebbe una media: saprebbe che
c'è una porta, ma non quando sbatte. Gli serve invece, per ogni istante, un
foglietto che dica che cosa succede nell'immagine in quell'istante. I foglietti
sono un materiale a parte, più fitto del riassunto del film: ne arrivano
ventiquattro al secondo, e il rumorista li ricopia in modo da averne uno per
ogni tacca del suono. Così, mentre scrive un pezzo di rumore, legge il foglietto
del suo istante.

Per esercitarsi, il rumorista usa anche registrazioni che hanno soltanto la
descrizione, senza film. Dove il film manca, sul tavolo mette un foglio bianco,
e il mestiere di fare rumori si impara lo stesso. Un altro rumorista, con uno
studio molto più grande, lega film e suono in modo più semplice: scrive il
contenuto di ogni immagine direttamente sul pezzo di suono che le corrisponde,
immagine per immagine. Produce effetti, ambienti e un sottofondo di strumenti,
ma non voci che parlano o che cantano.

`````

`````{tab} Superiore

MMAudio {cite}`cheng2025mmaudio` genera il latente audio con il flow matching.
Il latente viene da un VAE sullo spettrogramma mel, con un vocoder; nel modello
predefinito l'audio è a 16 kHz e il latente ha 31,25 token al secondo di 20
dimensioni. La generazione è condizionata da tre ingressi: le feature visive
$\mathbf{f}$ (CLIP, 8 fotogrammi al secondo, 1024 dimensioni), il testo
codificato $\mathbf{c}$ (77 token di CLIP, una riga per token) e le feature di
sincronia $\mathbf{g}$ (24 fotogrammi al secondo, 768 dimensioni). Queste ultime
sono prese da Synchformer, un encoder addestrato a riconoscere gli sfasamenti
fra video e audio.

L'articolo adotta la convenzione opposta a quella del libro, con il dato in
$t = 1$ e velocità $\mathbf{x}_1 - \mathbf{x}_0$. Nella convenzione del libro il
tempo è $1 - t$, la velocità cambia segno e la rete impara
$\mathbf{v}_\theta(\mathbf{x}_t, t, \mathbf{c}, \mathbf{f}, \mathbf{g}) \approx
\boldsymbol{\epsilon} - \mathbf{x}_0$, dove $\mathbf{x}_0$ è il latente audio.

L'architettura è una pila di blocchi {doc}`MM-DiT
</ModelliDiffusione/diffusion-transformer>` a tre rami (video, testo, audio),
con un'attenzione congiunta sulle tre sequenze concatenate, seguita da blocchi
con il solo ramo audio. Nei rami video e audio, al posto degli MLP, ci sono
convoluzioni 1D con kernel 3.

La {doc}`RoPE </Transformers/architettura>` ruota ogni coppia di coordinate di
query e chiave di un angolo proporzionale alla posizione, così che il punteggio
dipende soltanto dalla differenza fra le due posizioni. In MMAudio la RoPE è
**allineata** (*aligned RoPE*): le frequenze del flusso visivo sono scalate di
$31{,}25/8 \approx 3{,}91$, e il fotogramma $i$ ruota come se stesse alla
posizione $3{,}91\,i$, cioè nella posizione audio che gli corrisponde nel tempo
(la scala viene dal calcolo dei due orologi). Poiché non ci sono posizioni
assolute, il modello può generalizzare a durate diverse. Gli autori notano però
che la RoPE allineata, pur migliorando la sincronia, da sola non basta.

Il **modulo di sincronia** porta le feature $\mathbf{g}$ alla frequenza
dell'audio, ripetendo per ogni token audio la feature più vicina nel tempo; poi
le somma al condizionamento globale e le inietta *per token* con l'adaLN, nel
solo flusso audio. In questo modo la modulazione del token audio $j$ dipende
dalla feature della sua posizione, e non da un vettore unico per tutta la
sequenza, come avviene nell’{doc}`adaLN-zero
</ModelliDiffusione/diffusion-transformer>` e negli altri adaLN di MMAudio.
Gli autori motivano la scelta così: la sola attenzione aggrega le feature con
una distribuzione morbida, cioè con una media pesata di tutte, a scapito della
precisione, mentre la modulazione per token evita questa media.

L'addestramento usa insieme ai video anche coppie testo-audio, molto più
abbondanti (circa 180.000 video da 10 s di VGGSound contro 951.000 coppie
testo-audio); dove il video manca si usano token visivi vuoti, appresi durante
l'addestramento. Il modello predefinito ha 157 milioni di parametri.

Synchformer serve anche a misurare la sincronia. La metrica DeSync dell'articolo
è lo sfasamento, in secondi, che Synchformer stima fra il video e l'audio
generato, e va perciò minimizzata. Poiché anche questo giudice è un modello,
l'articolo affianca a DeSync un confronto fra gli istanti d'attacco dei suoni
generati e quelli annotati in un insieme di video {cite}`cheng2025mmaudio`.

Movie Gen Audio {cite}`polyak2024movie` ha 13 miliardi di parametri e un latente
di tipo DAC-VAE (un {doc}`codec neurale </Audio/codec-neurali>` senza il
quantizzatore RVQ, addestrato come VAE) a 25 Hz e 128 canali. Le feature visive
(MetaCLIP, per fotogramma) vengono ricampionate prendendo, per ogni fotogramma
audio, il fotogramma video più vicino; poi vengono proiettate e *sommate*
fotogramma per fotogramma al latente audio. Secondo il report, sommarle invece
di concatenarle lungo il tempo fornisce una supervisione diretta
dell'allineamento e lo migliora, mentre le feature di un autoencoder video
davano risultati molto peggiori. Un contesto audio mascherato, concatenato sui
canali, permette di estendere un audio e di riempirne le parti mancanti. Il
report dichiara che il modello genera effetti, ambienti e musica strumentale a
48 kHz, senza parlato né canto.

`````

## Due flussi che si guardano

Nei flussi accoppiati ogni modalità ha una propria torre di blocchi, e in ogni
blocco una cross-attention nei due versi permette ai token video di
guardare i token audio, e viceversa. Il problema della sincronia si presenta qui
in due punti: la cross-attention deve confrontare due sequenze che seguono
orologi diversi, e le due torri devono accordarsi sulla quantità di rumore che
resta da togliere a ciascun flusso. Ovi {cite}`low2025ovi` usa due torri uguali,
LTX-2 {cite}`hacohen2026ltx2` due torri diverse.

`````{tab} Elementare

Un pittore e un compositore lavorano allo stesso duetto. Ciascuno parte da una
bozza piena di scarabocchi e la ripulisce un poco alla volta. A ogni passata i
due si fermano un momento, guardano ciascuno la bozza dell'altro e tornano al
lavoro. Lavorano così due botteghe, che però organizzano il duetto in maniere
diverse.

Nella prima bottega i due studi sono identici, e i due artisti ripuliscono le
bozze sempre alla stessa velocità. Il pittore arriva con il mestiere già
imparato altrove; il compositore lo ha imparato da solo prima del duetto,
ascoltando moltissime voci. Quando cominciano a lavorare insieme non cambiano
il modo di dipingere o di comporre: imparano soltanto dove guardare, nella
propria bozza e in quella dell'altro. Mentre imparano, gli errori del quadro
contano 85 su 100 e quelli del suono 15.

Perché il duetto funzioni, inoltre, le misure dei due lavori devono essere in
proporzione. Se il pittore ha trentuno tele e il compositore centocinquantasette
battute, a ogni tela corrispondono poco più di cinque battute; se la proporzione
è sbagliata, il compositore sbaglia sempre di più man mano che il duetto
procede.

Nella seconda bottega il pittore ha lo studio più grande, perché un quadro
contiene molta più informazione di un suono. Per guardare l'uno il lavoro
dell'altro, i due si incontrano a un tavolo comune, della stessa misura per
tutti e due: ciascuno vi porta la propria bozza ridotta a quella misura, e
riporta nel proprio studio ciò che ha visto, adattandolo alle dimensioni dello
studio. Al tavolo confrontano il *quando*, e non il *dove*: il compositore
controlla in quale istante cade un gesto del pittore, e non in quale punto del
quadro.

L'ultimo accorgimento della seconda bottega riguarda la fiducia. Ciascuno dei
due, secondo il punto a cui è arrivato con il proprio lavoro, decide quanto
della sua bozza mostrare all'altro e quanto prestargli ascolto. Regola poi
quanto credere all'altro in base a quanto è ancora sporca la bozza che vede,
perché una bozza piena di scarabocchi dà indicazioni poco affidabili. In questo
modo le due ripuliture procedono d'accordo anche quando una delle due è più
avanti.

`````

`````{tab} Superiore

In Ovi {cite}`low2025ovi` le due torri sono identiche (larghezza 3072, FFN
14336, 24 teste, 30 blocchi), e in ogni blocco c'è una cross-attention nei due
versi. La torre video è inizializzata da un modello video preaddestrato
(Wan2.2 5B). La torre audio ha la stessa architettura ed è addestrata da zero,
prima da sola su centinaia di migliaia di ore di audio, soprattutto parlato, poi
insieme all'altra. Il VAE audio è quello 1D di MMAudio a 16 kHz, con il vocoder
BigVGAN; un solo T5 congelato legge un prompt che unisce la descrizione visiva e
il parlato.

Nell'addestramento congiunto gli FFN delle due torri restano congelati, e si
addestrano le attenzioni (5,7 miliardi di parametri su 11). I rumori sono
indipendenti, mentre il tempo $t$ è lo stesso per le due modalità; la perdita è
$0{,}85\,\mathcal{L}_{\text{v}} + 0{,}15\,\mathcal{L}_{\text{a}}$, e un solo
solutore di ODE serve per tutte e due. Per l'allineamento, con 31 fotogrammi
latenti contro 157 token audio, l'articolo, che dichiara di essersi ispirato a
MMAudio, scala la RoPE dell'audio di $31/157 \approx 0{,}197$. Ne segue che il
punteggio fra il fotogramma $i$ e il token $j$ dipende da $i - 0{,}197\,j$.
Questa scala fa coincidere le lunghezze delle due sequenze, ed è una delle due
scelte che il calcolo dei due orologi mette a confronto.

LTX-2 {cite}`hacohen2026ltx2` è **asimmetrico** (*asymmetric*): il flusso video
ha 14 miliardi di parametri e quello audio 5, perché le due modalità hanno
densità d'informazione molto diverse. Anche gli autoencoder sono separati, uno
per modalità, e questo permette di dare a ciascuna la codifica posizionale
adatta (3D per il video, 1D per l'audio). Ogni blocco esegue in sequenza la
self-attention nella propria modalità, la cross-attention al testo,
l'attenzione audio-video e l'FFN. Nell'attenzione audio-video si usa la sola
componente temporale della RoPE, perché la sincronia riguarda il tempo e non
l'allineamento spaziale. Il punteggio fra un token video e un token audio,
dunque, non dipende dalla riga né dalla colonna del token video, ma soltanto
dalla posizione nel tempo, che il report colloca su un asse comune ai due
flussi.

L’**adaLN incrociato** lega la modulazione dell’adaLN-zero (scala, spostamento e
porta) ai tempi di diffusione dei due flussi, $t_{\text{v}}$ e $t_{\text{a}}$,
che possono essere diversi (in Ovi coincidono). Il report lo descrive a parole,
senza dare una formula. Scritta come schema nella notazione dell'adaLN-zero,
l'attenzione che porta l'audio nel flusso video è

$$
\begin{aligned}
\mathbf{Q} &= \mathrm{mod}^{Q}_{t_{\text{v}}}
  \big(\mathbf{h}_{\text{v}}\mathbf{W}_Q\big),\\
\mathbf{K} &= \mathrm{mod}^{KV}_{t_{\text{a}}}
  \big(\mathbf{h}_{\text{a}}\mathbf{W}_K\big), \qquad
\mathbf{V} = \mathrm{mod}^{KV}_{t_{\text{a}}}
  \big(\mathbf{h}_{\text{a}}\mathbf{W}_V\big),\\
\mathbf{h}_{\text{v}} &\leftarrow \mathbf{h}_{\text{v}}
  + \boldsymbol{\alpha}(t_{\text{a}}) \odot
  \big(\mathrm{Attn}(\mathbf{Q}, \mathbf{K}, \mathbf{V})\,\mathbf{W}_O\big),
\end{aligned}
$$

dove $\mathbf{h}_{\text{v}}$ e $\mathbf{h}_{\text{a}}$ sono gli stati dei due
flussi, con una riga per token e rispettivamente $d_{\text{v}}$ e $d_{\text{a}}$
colonne. Le proiezioni $\mathbf{W}_Q \in \mathbb{R}^{d_{\text{v}} \times
d_{\text{av}}}$ e $\mathbf{W}_K, \mathbf{W}_V \in \mathbb{R}^{d_{\text{a}}
\times d_{\text{av}}}$ portano le due torri, che hanno larghezze diverse, alla
dimensione comune $d_{\text{av}}$. La proiezione $\mathbf{W}_O \in
\mathbb{R}^{d_{\text{av}} \times d_{\text{v}}}$ riporta poi l'uscita
dell'attenzione alla larghezza della torre che la riceve, e senza di essa la
somma con $\mathbf{h}_{\text{v}}$ non si potrebbe eseguire. Il report descrive
le proiezioni verso la dimensione comune, ma non quella d'uscita: $\mathbf{W}_O$
appartiene quindi allo schema e non alla descrizione del report, con lo stesso
ruolo della proiezione con cui l'attenzione a più teste ricompone le teste.

La modulazione $\mathrm{mod}_t(\mathbf{z}) = \big(1 +
\boldsymbol{\gamma}(t)\big) \odot \mathbf{z} + \boldsymbol{\beta}(t)$ ha scala e
spostamento di $d_{\text{av}}$ componenti, calcolati dal tempo $t$ e applicati a
ogni riga. Gli apici $Q$ e $KV$ distinguono le due modulazioni, che hanno
parametri propri. La porta $\boldsymbol{\alpha}$, invece, ha $d_{\text{v}}$
componenti.

Le query sono modulate dal passo del flusso video, le chiavi e i valori dal
passo del flusso audio: in questo modo ciascuna modalità regola in che misura
la propria rappresentazione è ricettiva verso l'altra, o esposta all'altra. La
RoPE temporale ruota query e chiavi prima del prodotto scalare. L'uscita
dell'attenzione, riportata da $\mathbf{W}_O$ alla larghezza del flusso video,
passa poi per la porta $\boldsymbol{\alpha}$, che dipende dal passo dell'altra
modalità e dosa quanta informazione incrociata entra in quella fase della
rimozione del rumore. Per il flusso audio la formula si ottiene scambiando gli
indici, con $\mathbf{W}_O \in \mathbb{R}^{d_{\text{av}} \times d_{\text{a}}}$.

Nella presentazione generale dell'architettura il report dice anche che scala e
spostamento di una modalità sono condizionati dagli stati dell'altra,
soprattutto quando i passi di diffusione o le risoluzioni temporali dei due
flussi sono diversi. Lo schema, però, segue la descrizione del blocco, in cui
è la porta a dipendere dall'altra modalità.

`````

## Un flusso solo

Il terzo schema elimina la distinzione fra torri. Le rappresentazioni di tutte
le modalità, ciascuna prodotta dal proprio encoder o dal proprio autoencoder,
formano una sola sequenza, che un solo Transformer attraversa con gli stessi
parametri per tutte. Le modalità si distinguono soltanto nei livelli d'ingresso
e d'uscita e nella modulazione {doc}`adaLN
</ModelliDiffusione/diffusion-transformer>`, cioè nella scala e nello
spostamento che regolano ogni blocco: in questi punti ciascuna modalità ha
parametri propri. L'esempio di questo schema con un'architettura dichiarata è
MiniMax H3 {cite}`minimax2026h3`, descritto soltanto nel README del suo
repository e non in un lavoro sottoposto a revisione.

`````{tab} Elementare

Nella terza bottega non ci sono un pittore e un compositore, ciascuno nel
proprio studio. C'è un solo artigiano, che lavora al quadro, alla musica e al
copione sullo stesso banco, con le stesse mani e gli stessi attrezzi: non ha
pennelli riservati al quadro né strumenti riservati alla musica. Non deve
fermarsi a guardare il lavoro di un altro, perché tutti i pezzi gli stanno già
davanti, uno accanto all'altro.

Ogni materiale arriva già compresso a modo suo. Alla porta un addetto, diverso
per ciascun materiale, lo mette nel formato del banco, e all'uscita un altro
addetto lo riporta al formato di partenza. Fra la porta e l'uscita, l'unica cosa
che cambia da un materiale all'altro è un foglio di istruzioni, uno per
materiale, che dice all'artigiano come regolare la presa. Le istruzioni dei
fogli, messe insieme, sono più di un terzo di tutto ciò che la bottega ha
imparato; però si possono preparare una volta per tutte e conservare in un
cassetto, e per lavorare basta il cassetto, senza chi le ha scritte.

Di questa bottega si sa soltanto ciò che dice il cartello sulla porta, e il
cartello non dice come l'artigiano abbia imparato il mestiere, né quante
ripassate faccia su ogni lavoro, né su quali opere si sia esercitato.

`````

`````{tab} Superiore

Ciò che segue riporta quanto dichiara il README di MiniMax H3
{cite}`minimax2026h3`. Il testo passa per un encoder di linguaggio e visione
(Qwen3-VL-32B), gli ingressi visivi per lo stesso encoder e per un VAE visivo,
l'audio per un VAE audio. Le rappresentazioni così ottenute sono organizzate in
una sola sequenza multimodale impacchettata, con una RoPE tridimensionale sul
tempo, sull'altezza e sulla larghezza. Un solo Transformer denso a flusso
unico, da 33 miliardi di parametri, attraversa la sequenza e predice insieme i
latenti video e audio.

Né l'attenzione né gli FFN hanno parti specifiche per una modalità: i parametri
propri di ciascuna modalità stanno soltanto nei livelli d'ingresso e d'uscita e
nei rami adaLN. Il README non dà formule. Scritto come schema nella forma
dell'adaLN-zero, ogni sottoblocco $g_\theta$ (l'attenzione o l'FFN) aggiorna lo
stato $\mathbf{h}$ di un token video come

$$
\mathbf{h} \leftarrow \mathbf{h} + \boldsymbol{\alpha}_{\text{v}}(t) \odot
g_\theta\Big(\big(1 + \boldsymbol{\gamma}_{\text{v}}(t)\big) \odot
\mathrm{LN}(\mathbf{h}) + \boldsymbol{\beta}_{\text{v}}(t)\Big),
$$

dove $\theta$ è comune a tutte le modalità, $\mathrm{LN}$ è la normalizzazione
di strato, e scala $\boldsymbol{\gamma}_{\text{v}}$, spostamento
$\boldsymbol{\beta}_{\text{v}}$ e porta $\boldsymbol{\alpha}_{\text{v}}$ vengono
dai rami adaLN del video. Per un token audio o di testo la formula è la stessa,
con lo stesso $\theta$ e i rami della sua modalità. Nell'attenzione, $g_\theta$
fa interagire tutti i token della sequenza impacchettata. Nell’{doc}`MM-DiT
</ModelliDiffusione/diffusion-transformer>`, invece, anche le proiezioni
dell'attenzione e l'FFN hanno parametri propri di ogni modalità,
$\theta_{\text{v}}$, $\theta_{\text{a}}$ e così via, e le modalità si incontrano
soltanto nell'attenzione congiunta.

I rami adaLN contano da soli circa 13 miliardi di parametri. Secondo il README
le loro uscite si possono precalcolare e conservare, così che per la sola
inferenza non serve caricare quei parametri. Che la modulazione dipenda soltanto
dal passo $t$ e dalla modalità, come nella formula, è un'ipotesi dello schema:
il README non lo scrive, ma la dichiarazione sulle uscite precalcolate è
compatibile con questa ipotesi.

Il VAE visivo comprime 16 volte lo spazio e 4 volte il tempo, con 24 canali, e
la patch 1×2×2 porta a 32 la riduzione spaziale. Il VAE audio usa lo stesso
encoder per i due canali stereo e porta i 32 kHz a 40 token al secondo per
canale. Nel calcolo dei due orologi, quindi, H3 ha 6,67 token audio per
fotogramma latente, contando un canale solo. Il README non dichiara l'obiettivo
dell'addestramento (diffusione o flow matching), né il numero di passi, né i
dati.

`````

## La guida a due termini

La guida senza classificatore {cite}`ho2022classifier` con una sola condizione,
quella della {doc}`sezione sulla guida </ModelliDiffusione/guida>`, è
un'estrapolazione: parte dalla predizione senza condizione e va oltre la
predizione con condizione, lungo la direzione che porta dall'una all'altra. Un
sistema con due modalità ha due condizioni, il testo e l'altra modalità, e
LTX-2 applica la guida a ciascuna separatamente, con un termine proprio.

Sia $M(\mathbf{x}, \mathbf{c}, \mathbf{m})$ l'uscita del modello di un flusso
(la velocità), dove $\mathbf{x}$ è il latente di quel flusso, $\mathbf{c}$ il
testo codificato (una matrice con una riga per token) e $\mathbf{m}$ le feature
dell'altro flusso; il simbolo $\varnothing$ indica una condizione tolta, e il
tempo di diffusione è sottinteso. La guida a due termini di LTX-2 parte
dall'uscita completa e le aggiunge due differenze, ciascuna con il proprio peso:
quella fra l'uscita completa e l'uscita senza testo, e quella fra l'uscita
completa e l'uscita senza l'altra modalità. In formula,

$$
\hat M = M(\mathbf{x}, \mathbf{c}, \mathbf{m})
+ s_T\big(M(\mathbf{x}, \mathbf{c}, \mathbf{m})
- M(\mathbf{x}, \varnothing, \mathbf{m})\big)
+ s_M\big(M(\mathbf{x}, \mathbf{c}, \mathbf{m})
- M(\mathbf{x}, \mathbf{c}, \varnothing)\big),
$$

dove $s_T$ è il peso della guida sul testo e $s_M$ quello della guida sull'altro
flusso. Il report usa $s_T = 3$ e $s_M = 3$ per il flusso video, e $s_T = 7$ e
$s_M = 3$ per quello audio {cite}`hacohen2026ltx2`. Nella notazione del libro,
in cui $w = 1$ dà la predizione condizionata, la guida con il solo termine del
testo corrisponde a $w = 1 + s_T$. Il calcolo della guida a due termini verifica
la riscrittura della formula come somma pesata delle tre uscite, il caso con
$s_M = 0$ e la stessa combinazione su tre numeri scelti a mano.

```python
import numpy as np

rng = np.random.default_rng(0)
d = 6
M = rng.normal(size=d)                   # uscita con testo e altra modalita'
M_senza_testo = rng.normal(size=d)       # testo tolto, altra modalita' presente
M_senza_altra = rng.normal(size=d)       # testo presente, altra modalita' tolta

def guida(s_T, s_M):
    """Guida a due termini: un'estrapolazione per ciascuna condizione tolta."""
    return M + s_T * (M - M_senza_testo) + s_M * (M - M_senza_altra)

for nome, (s_T, s_M) in {"video": (3, 3), "audio": (7, 3)}.items():
    esteso = (1 + s_T + s_M) * M - s_T * M_senza_testo - s_M * M_senza_altra
    print(f"{nome}: pesi {1 + s_T + s_M:+d} {-s_T:+d} {-s_M:+d}, somma "
          f"{(1 + s_T + s_M) - s_T - s_M}, le due scritture coincidono: "
          f"{np.allclose(guida(s_T, s_M), esteso)}")

# senza il secondo termine resta la guida di un solo termine, con w = 1 + s_T
w = 1 + 7
una_sola = M_senza_testo + w * (M - M_senza_testo)
print("con s_M = 0 resta la guida a un termine, w = 1 + s_T:",
      np.allclose(guida(7, 0), una_sola))

# le tre prove riassunte in un numero ciascuna (inventati), con s_T = 7, s_M = 3
completa, senza_testo, senza_altra = 10, 8, 9
spinte = completa + 7 * (completa - senza_testo) + 3 * (completa - senza_altra)
in_pesi = 11 * completa - 7 * senza_testo - 3 * senza_altra
print(f"tre numeri: {completa} + 7 x {completa - senza_testo} + 3 x "
      f"{completa - senza_altra} = {spinte}; in pesi: 11 x {completa} "
      f"- 7 x {senza_testo} - 3 x {senza_altra} = {in_pesi}")
```

```text
video: pesi +7 -3 -3, somma 1, le due scritture coincidono: True
audio: pesi +11 -7 -3, somma 1, le due scritture coincidono: True
con s_M = 0 resta la guida a un termine, w = 1 + s_T: True
tre numeri: 10 + 7 x 2 + 3 x 1 = 27; in pesi: 11 x 10 - 7 x 8 - 3 x 9 = 27
```

`````{tab} Elementare

Una fonica vuole che il suono di una scena sia più fedele al copione e più
legato all'immagine, e per ottenerlo fa preparare al suo assistente tre prove.
Nella prima l'assistente segue il copione e guarda il film; nella seconda ignora
il copione e guarda soltanto il film; nella terza segue il copione ma tiene gli
occhi chiusi.

Poi la fonica confronta le prove: la differenza fra la prova completa e quella
senza copione è ciò che il copione aggiunge, e la differenza rispetto a quella
senza film è ciò che il film aggiunge. In ciascuna di queste due direzioni la
fonica dà al suono una spinta in più, di un'intensità che sceglie lei: per il
suono di una scena, sette volte la differenza del copione e tre volte quella del
film. La prova finale parte da quella completa e somma le due spinte.

Con tre numeri inventati il conto si fa a mano. Supponiamo che ogni prova si
riassuma in un numero solo: 10 la completa, 8 quella senza copione, 9 quella
senza film. Il copione aggiunge allora 2 e il film 1, e la prova finale vale
10 + 7 × 2 + 3 × 1 = 27.

Lo stesso 27 si ottiene contando quante volte entra ciascuna prova. La prova
completa entra una volta da sola, sette volte nella spinta del copione e tre
volte in quella del film, cioè 1 + 7 + 3 = 11 volte; quella senza copione si
toglie sette volte, quella senza film tre volte, e infatti 11 × 10 − 7 × 8 − 3 ×
9 = 27. I tre numeri per cui si moltiplicano le prove, cioè i pesi 11, −7 e −3,
hanno per somma uno. Per questo, se le tre prove fossero uguali, la prova finale
sarebbe identica a loro: la spinta nasce soltanto dalle differenze. Infine, se
la spinta del film è zero, resta soltanto quella del copione: la spinta che si
dà quando c'è una cosa sola da seguire.

Il pericolo è esagerare, perché ogni spinta va già oltre ciò che le tre prove,
da sole, autorizzano. Una spinta moderata dà una scena più fedele; una spinta
eccessiva dà una caricatura, che nessun attore potrebbe recitare.

`````

`````{tab} Superiore

La formula richiede tre uscite del modello per passo, quella completa e le due
con una condizione tolta, contro le due della guida a un termine. Raccogliendo i
termini, la si riscrive come somma pesata delle tre uscite,

$$
\hat M = (1 + s_T + s_M)\,M(\mathbf{x}, \mathbf{c}, \mathbf{m})
- s_T\,M(\mathbf{x}, \varnothing, \mathbf{m})
- s_M\,M(\mathbf{x}, \mathbf{c}, \varnothing).
$$

Per il flusso video i pesi sono $+7, -3, -3$ e per l'audio $+11, -7, -3$; in
entrambi i casi la somma è 1, come stampa il calcolo della guida a due termini.
La combinazione è quindi affine: dove le tre uscite coincidono, anche l'uscita
guidata coincide con loro, perché la guida agisce soltanto sulle differenze. Con
$s_M = 0$ resta la {doc}`guida a un termine </ModelliDiffusione/guida>` con
$w = 1 + s_T$, nella convenzione in cui $w = 1$ dà la predizione condizionata.

Ciascuna differenza, a meno di un fattore che dipende solo da $t$ (sul percorso
rettilineo la velocità è una funzione affine del punteggio), stima un gradiente
della regola di Bayes. La prima stima $\nabla_{\mathbf{x}}\log
p(\mathbf{c}\mid\mathbf{x},\mathbf{m})$, cioè la direzione che rende il testo
più verosimile dati il latente e l'altra modalità; la seconda stima
$\nabla_{\mathbf{x}}\log p(\mathbf{m}\mid\mathbf{x},\mathbf{c})$, la direzione
che rende più verosimile l'altra modalità dati il latente e il testo. Il
termine con $s_T$ spinge perciò l'uscita lontano da ciò che il modello
produrrebbe ignorando il testo, e quello con $s_M$ la spinge lontano da ciò che
produrrebbe ignorando l'altra modalità. Il report osserva, senza darne una
misura, che aumentare $s_M$ migliora la sincronia temporale e la coerenza
semantica fra video e audio {cite}`hacohen2026ltx2`.

Valgono anche qui le riserve della guida a un termine, per ciascuno dei due
termini: con $s_T > 0$ o $s_M > 0$ si estrapola oltre il punto che il teorema di
Bayes autorizza, e il risultato non è un campione della distribuzione inclinata.

`````

## Dove la sincronia si rompe

I clip generati da questi sistemi sono brevi: 5 secondi per Ovi
{cite}`low2025ovi`, da 4 a 15 per MiniMax H3 {cite}`minimax2026h3`, fino a 20
per LTX-2 {cite}`hacohen2026ltx2`, fino a 30 in una sola generazione per Movie
Gen Audio, che oltre questa durata procede per estensione
{cite}`polyak2024movie`. Il report di LTX-2 dichiara che oltre i 20 secondi
circa possono comparire una deriva temporale e una sincronia degradata, ma non
ne indica la causa. Il disaccordo fra le due scale di Ovi, ricavato dal calcolo
dei due orologi, è un fenomeno diverso: con la scala ricalcolata su ciascun clip
resta di circa un fotogramma latente in fondo al clip, a qualunque durata, e non
cresce con essa. C'è poi un limite nel tipo di suoni: Movie Gen Audio genera
effetti, ambienti e musica strumentale, e dichiara di escludere parlato e canto.

`````{tab} Elementare

```{admonition} Da ricordare
:class: important
- Il suono e le immagini seguono due orologi diversi, con poche tacche al
  secondo per le immagini e molte di più per il suono, e per metterli d'accordo
  serve un righello comune. Il righello si può tracciare in due modi
  ragionevoli, contando i secondi o facendo cominciare e finire insieme le due
  strisce; poiché la prima tacca delle immagini è più corta delle altre, i due
  modi danno due letture che si separano poco a poco, fino a circa una tacca di
  immagini in fondo alla striscia, qualunque sia la lunghezza del filmato.
- L'orecchio può notare uno scarto più breve di una tacca di suono: la
  precisione che serve sta quindi fra una tacca e l'altra, e il righello da solo
  non la garantisce.
- Il suono si può generare guardando il film già fatto (la cascata), con due
  torri che si guardano a ogni blocco (i flussi accoppiati) o con una sola torre
  che lavora su tutti i materiali con gli stessi attrezzi (il flusso unico).
  Nella cascata il film non cambia mai.
- Per spingere il suono verso il copione e insieme verso il film si fanno tre
  prove (completa, senza copione, senza film) e si danno due spinte; i pesi
  delle tre prove, 11, −7 e −3 per il suono, hanno per somma uno.
- I clip sono brevi, e in LTX-2, oltre una ventina di secondi, la sincronia può
  peggiorare.
```

`````

`````{tab} Superiore

```{admonition} Da ricordare
:class: important
- Le due frequenze $r_v$ e $r_a$ definiscono due griglie, e nessun passo è più
  fine della soglia di 25 ms: la griglia fissa l'accoppiamento, e la precisione,
  per deduzione, deve stare nel contenuto dei latenti. Un errore di scala cresce
  linearmente con l'indice. In Ovi la scala dei conteggi ($31/157$) e quella
  delle frequenze ($r_v/r_a$) si separano di 142 ms in fondo al clip; lo scarto
  nasce dal «+1» del primo latente, e con la scala ricalcolata su ogni clip
  resterebbe di circa un latente a qualunque durata.
- Gli schemi sono tre. Nella cascata il modello stima $p(\mathbf{x}_{\text{a}}
  \mid \mathbf{x}_{\text{v}})$, con RoPE allineata e modulazione per token
  (MMAudio, scala $31{,}25/8$) o con la somma per fotogramma (Movie Gen Audio).
  Nei flussi accoppiati una cross-attention lavora a ogni blocco, con la
  RoPE scalata (Ovi, $31/157$) o con la sola componente temporale (LTX-2, 14B
  più 5B, adaLN incrociato). Nel flusso unico i parametri di attenzione e FFN
  sono comuni a tutte le modalità, e i rami adaLN sono propri di ciascuna
  (MiniMax H3, fonte non sottoposta a revisione).
- La guida a due termini aggiunge alla predizione completa una differenza per
  il testo tolto, pesata da $s_T$, e una per l'altra modalità tolta, pesata da
  $s_M$. Richiede tre uscite per passo, i suoi pesi hanno per somma 1, e con
  $s_M = 0$ si riduce alla guida a un termine; le riserve sull'estrapolazione
  fatte per quella valgono per ciascuno dei due termini.
- Le fonti su Veo 3 dichiarano la diffusione congiunta su audio e video, ma non
  dicono se i due flussi abbiano due torri o una. Per LTX-2 il report dichiara
  possibili, oltre circa 20 s, una deriva temporale e una sincronia degradata,
  senza indicarne la causa.
```

`````

In tutti questi sistemi il suono ha accanto un'immagine con cui accordarsi:
quando la porta sbatte, il colpo va messo nell'istante in cui la si vede
chiudersi. In una canzone nessuna immagine indica quando cade ciascuna parola
del testo, e come stabilirlo è la domanda che attraversa il {doc}`capitolo
sulla generazione di musica </GenerazioneMusica/overview>`.
