---
titolo_ricerca: "Generazione di audio e musica con l'AI"
descrizione: "Come si genera suono: da WaveNet a MusicGen, i token audio, la
  musica da un testo, la diffusione. Con i limiti aperti e la questione del
  copyright."
---
# Generare suono e musica

Con i {doc}`codec neurali </Audio/codec-neurali>` il suono ha ormai un
alfabeto: un codec riduce un secondo di audio a qualche centinaio di simboli, e
dai simboli ricostruisce il suono. Finora il codec è servito a comprimere:
trascriveva un suono che esisteva già, e poi lo restituiva. I simboli, però,
non portano traccia della loro origine: se al decoder si passa una sequenza di
simboli inventata, il decoder la trasforma in suono allo stesso modo.

Da qui nasce un modo di generare suono. Se un secondo di musica si può
trascrivere in qualche centinaio di token, il modello che prevede la parola
successiva a «Il gatto nero salta sul…» può prevedere allo stesso modo il
*suono* successivo, un token audio alla volta. Un modello di linguaggio
addestrato su sequenze di token audio stima
$P(k_i \mid k_1, \dots, k_{i-1})$, la probabilità di ciascun token dati tutti i
precedenti, e genera audio nuovo campionando un token dopo l'altro da questa
distribuzione. Rispetto al testo cambia soltanto l'alfabeto: il modello è lo
stesso.

Su questa idea si regge il passaggio dalla compressione alla generazione, fino
ai sistemi a cui si chiede «una ballata malinconica al pianoforte» e che la
compongono. Prima dei token, però, si è seguita una strada più diretta, che
genera l'onda stessa, un campione dopo l'altro. Partiamo da questa strada,
perché è con essa che una rete ha mostrato di saper generare suono di qualità.

## La via storica: WaveNet, campione per campione

**WaveNet** {cite}`oord2016wavenet`, presentata da DeepMind nel 2016, genera
l'audio grezzo nel modo più diretto: produce l'onda un campione alla volta, e
calcola ciascun campione a partire da tutti quelli già prodotti. Nelle prove
d'ascolto sul parlato in inglese ha ottenuto un punteggio medio di 4,21 su 5,
contro 3,86 del miglior sistema concatenativo, che compone la voce unendo
frammenti di parlato registrato, e 3,67 di un sistema parametrico. Un modello
che genera direttamente l'onda superava quindi, all'ascolto, i migliori sistemi
allora in uso.

WaveNet ricompare nel capitolo successivo, nella {doc}`sezione sulla sintesi
vocale </SpeechRecognition/sintesi-vocale>`, nel ruolo di *vocoder*: il
componente che riceve lo spettrogramma (l'immagine del suono) e ne ricava
l'onda che esce dagli altoparlanti. In quel ruolo WaveNet è stata poi
sostituita da reti che generano tutta l'onda in parallelo, e quella sezione
racconta anche questo passaggio. Una di queste reti è HiFi-GAN
{cite}`kong2020hifi`: su una GPU genera audio a 22,05 kHz, e lo fa 167,9 volte
più velocemente del tempo reale. Qui interessa invece l'origine del metodo.

`````{tab} Elementare

Un'onda sonora si può disegnare su carta millimetrata, un puntino alla volta,
da sinistra a destra. Ogni puntino segna l'altezza dell'onda in un istante, e
per decidere dove metterlo guardi indietro, ai puntini che hai già segnato, in
modo che la curva resti coerente. Riguardarli tutti, uno per uno, a ogni
puntino nuovo vorrebbe dire rileggere ogni volta migliaia di puntini. Allora
prendi appunti. Accanto a ogni puntino ne scrivi uno che riassume quel puntino
e quello prima. Poi ne scrivi un secondo, che mette insieme il primo appunto di
quel puntino e il primo appunto di due posti prima, e così riassume quattro
puntini; per il terzo guardi quattro posti prima, e i puntini riassunti sono
otto. A ogni appunto la distanza raddoppia, e raddoppia anche il tratto
riassunto: con una decina di appunti copri un tratto di mille puntini, e per
scriverne uno bastano sempre due sguardi. Così, per decidere il puntino nuovo,
basta leggere gli appunti dell'ultimo puntino segnato.

Poi ricominci da vicino con un secondo giro di appunti, che questa volta non
parte dai puntini ma dagli ultimi appunti del primo giro. Ciascuno di quelli
riassume già mille puntini, e così il secondo giro arriva ad altri mille
puntini più indietro. Ogni giro aggiunto allunga lo sguardo di altri mille
puntini. In avanti, invece, non guardi mai, perché più avanti il foglio è
ancora bianco.

WaveNet disegna sedicimila puntini al secondo, perché tante sono le misure al
secondo con cui di solito si elabora la voce (i $16\,000$ della {doc}`sezione
sul suono digitale <dal-suono-alle-feature>`). Un minuto di musica ne richiede
quasi un milione. Ogni puntino dipende dai precedenti: non si può lavorare in
anticipo, e per segnare un puntino bisogna aspettare che quello prima sia
pronto. [Per questo WaveNet, pur suonando benissimo, era lenta]{.pt-matita}.
Quanto fosse lenta lo mostra *Parallel WaveNet* {cite}`oord2018parallel`, il
lavoro che DeepMind pubblicò l'anno dopo per rimediare. Per guadagnare in
fedeltà, quel lavoro disegna un'onda più fitta di quella usata di solito per
la voce, con ventiquattromila puntini al secondo invece di sedicimila. Sulla
scheda grafica di allora la WaveNet originale ne segnava centosettantadue al
secondo: per un secondo di parlato servivano quindi più di due minuti di
calcolo.

`````

`````{tab} Superiore

WaveNet fattorizza in modo autoregressivo la probabilità dell'onda
$\mathbf{x} = (x_1, \dots, x_T)$, come un modello di linguaggio i cui simboli
sono i campioni:

$$
p(\mathbf{x}) = \prod_{t=1}^{T} p(x_t \mid x_1, \dots, x_{t-1}),
$$

dove $x_t$ è il campione audio al passo $t$. È la forma d'onda campionata
introdotta con il suono digitale, dove i singoli campioni si scrivevano
$x[n]$. Due scelte architetturali rendono praticabile questo modello.

La prima è la quantizzazione. Poiché predire un valore reale continuo sarebbe
scomodo, l'ampiezza viene ridotta a $256$ livelli (un byte per campione) con la
compansione **$\mu$-law**, descritta subito dopo, e la rete emette una softmax
su quelle $256$ classi.

La seconda sono le **convoluzioni causali dilatate**. Sono «causali» perché
ogni campione vede solo il passato, mai il futuro, che non esiste ancora. Sono
«dilatate» perché, da uno strato al successivo, la distanza fra gli ingressi
del filtro raddoppia ($1, 2, 4, 8, \dots$): con dilatazione $d$ i campioni
saltati fra un ingresso e il successivo sono $d-1$, quindi con dilatazione
pari a $1$ la convoluzione è quella ordinaria. Il raddoppio non prosegue
indefinitamente: sale fino a $512$ e poi ricomincia da $1$, e la rete è una
pila di blocchi di questo tipo.

Il campo recettivo, cioè il numero di campioni d'ingresso da cui dipende
un'uscita, cresce in modo *esponenziale* con la profondità all'interno di un
blocco, e in modo proporzionale al numero dei blocchi quando i blocchi si
impilano. Con filtri di lunghezza $2$, $J$ strati per blocco (dilatazioni
$1, 2, \dots, 2^{J-1}$) e $B$ blocchi, il campo recettivo è

$$
R = 1 + B\,(2^{J} - 1)
$$

campioni. Ad esempio, un blocco con $J = 10$ copre $1024$ campioni, come
riporta l'articolo, e tre blocchi ne coprono $3070$, cioè $192$ ms a $16$ kHz,
senza il costo di una convoluzione densa estesa a tutta la finestra.

L'articolo non dice quanti blocchi usino i suoi esperimenti, e il campo
recettivo dichiarato varia molto da un esperimento all'altro. Nel modello che
sintetizza la voce da un testo, a $16$ kHz, è di duecentoquaranta millisecondi,
cioè $3840$ campioni, il che richiede almeno quattro blocchi; nel modello che
genera parlato libero è di circa trecento; nel modello addestrato sulla musica
è di qualche secondo, comunque troppo poco per dare coerenza a un brano.

Resta il limite strutturale dell'autoregressione *sui campioni grezzi*: [la
generazione richiede $T$ passi sequenziali, sedicimila per ogni secondo a $16$
kHz, e in inferenza nessuno di essi si può eseguire in parallelo]{.pt-matita}.
È questo il collo di bottiglia che la generazione per token aggira.

`````

La **compansione** $\mu$-law permette a WaveNet di rappresentare ogni campione
con uno fra appena $256$ valori. Prima della quantizzazione l'ampiezza del
segnale passa attraverso una curva logaritmica, che espande i valori piccoli e
comprime quelli grandi; dopo, la curva inversa riporta l'ampiezza alla scala
originale. Il nome viene da *com*primere ed es*pandere*, e non è un refuso per
«compressione».

La scelta del logaritmo viene dalla percezione. L'orecchio è sensibile,
all'incirca, alle variazioni *relative* dell'intensità (è la legge di Weber e
Fechner): raddoppiare un sussurro si sente quanto raddoppiare un colpo di
grancassa, mentre una stessa variazione in valore assoluto è enorme sul
sussurro e impercettibile sul colpo. Per questo un suono debole va conservato
con la stessa cura di uno forte.

La tecnica è più vecchia della rete. Da mezzo secolo la telefonia digitale
trasmette la voce con lo standard G.711, del 1972, definito dal comitato che
oggi si chiama ITU-T. Lo standard ne prevede due varianti, la $\mu$-law, usata
in Nord America e in Giappone, e la A-law, usata in Europa. WaveNet adotta la
prima senza modifiche, con $\mu = 255$, dove il parametro (la lettera greca
«mi») stabilisce quanto forte sia la compressione.

`````{tab} Elementare

Su un righello con le tacche tutte alla stessa distanza, un sussurro non trova
posto: l'altezza della sua onda cade fra una tacca e l'altra e viene
arrotondata male. Siccome questi arrotondamenti cadono un po’ sopra e un po’
sotto senza alcuna regola, nel disegno che ne esce il sussurro è coperto da un
fruscio. I suoni forti, al contrario, hanno tacche in abbondanza. L'idea della
$\mu$-law è spostare le tacche: fitte dove il suono è debole, più rade dove è
forte, in modo che ogni suono venga arrotondato con la cura che richiede. Su
una nota che sfuma fino quasi al silenzio, il righello con le tacche spostate
restituisce l'onda quasi intatta anche nelle code più delicate, dove il
righello a tacche uguali la sommerge nel fruscio.

Spostare le tacche ha però un rovescio, che si vede nelle misure. Sui picchi le
tacche della $\mu$-law sono rade, e proprio lì cade l'errore singolo più
grande del brano. Su una nota sintetica che sfuma, l'errore massimo vale
quattro millesimi dell'altezza massima con il righello a tacche uguali e due
centesimi con quello a tacche spostate, cinque volte tanto.

Questa misura peggiora di cinque volte, eppure il suono migliora. L'errore
massimo, infatti, capita dove c'è un colpo forte, che copre il proprio
difetto, mentre nel silenzio non c'è nulla che possa coprire un errore. Su una
nota tenuta, che non cala mai di volume, non c'è invece nessun sussurro da
proteggere: le tacche fitte riservate ai suoni deboli non servono a niente, e
il righello a tacche uguali torna a essere il migliore.

Per WaveNet c'è anche un vantaggio pratico. Scegliere ogni puntino fra $256$
possibilità è un test a crocette ancora gestibile, e $256$ sono le combinazioni
di otto risposte sì/no della {doc}`sezione sui codec <codec-neurali>`, cioè
otto bit, un byte. La registrazione di partenza, quella dei CD, usa sedici bit,
che danno $65\,536$ possibilità: un test a crocette con sessantacinquemila
risposte, da ripetere per ogni puntino, non è praticabile.

`````

`````{tab} Superiore

La quantizzazione lineare, con i suoi gradini tutti uguali, spreca precisione
sui suoni forti e ne lascia troppo poca a quelli deboli. La $\mu$-law comprime
il segnale con un logaritmo *prima* di quantizzarlo, in modo da dedicare più
livelli alle ampiezze piccole; in decodifica si applica la trasformazione
inversa. La compressione è definita da

$$
F(x) = \operatorname{sign}(x)\,
\frac{\ln\!\left(1 + \mu\,|x|\right)}{\ln\!\left(1 + \mu\right)},
\qquad \mu = 255,
$$

dove $x \in [-1, 1]$ è il campione normalizzato, $\operatorname{sign}$ ne
conserva il segno e $\mu = 255$ è il parametro di compressione, scelto per
$256$ livelli, cioè $8$ bit. Verifichiamo l'effetto su due segnali che
differiscono solo per la gamma dinamica, una nota che sfuma quasi fino al
silenzio e la stessa nota tenuta a volume costante:

```python
import numpy as np

mu = 255  # 8 bit -> 256 livelli, come nel WaveNet originale

def comprimi(x):                 # mu-law: schiaccia verso le ampiezze piccole
    return np.sign(x) * np.log1p(mu * np.abs(x)) / np.log1p(mu)

def espandi(y):                  # operazione inversa
    return np.sign(y) * ((1 + mu) ** np.abs(y) - 1) / mu

def a_8bit(v):                   # da [-1, 1] a 256 livelli interi e ritorno
    q = np.round((v + 1) / 2 * mu).astype(int)     # 0..255: un byte per campione
    return q / mu * 2 - 1

def snr_segmentale(x, xh, win=320):                # SNR medio su finestre di 20 ms
    n = (len(x) // win) * win
    ps = np.sum(x[:n].reshape(-1, win)**2, axis=1)
    pe = np.sum((x[:n]-xh[:n]).reshape(-1, win)**2, axis=1)
    m = (ps > 1e-9) & (pe > 1e-12)                 # ignora i frame di puro silenzio
    return np.mean(10*np.log10(ps[m]/pe[m]))

# due segnali di prova, un secondo l'uno, che differiscono solo per la gamma
t = np.linspace(0, 1, 16000, endpoint=False)       # 1 s a 16 kHz
armoniche = np.sin(2*np.pi*220*t) + 0.5*np.sin(2*np.pi*440*t)
prove = {
    "nota che sfuma": armoniche * np.exp(-5*t),    # gamma dinamica ampia
    "nota tenuta":    armoniche,                   # gamma dinamica stretta
}

for nome, x in prove.items():
    x = x / np.max(np.abs(x))                      # normalizza in [-1, 1]
    x_mulaw   = espandi(a_8bit(comprimi(x)))       # 8 bit CON compansione mu-law
    x_lineare = a_8bit(x)                          # 8 bit SENZA (quantizz. lineare)
    print(f"{nome}:")
    print(f"  errore massimo   mu-law {np.max(np.abs(x - x_mulaw)):.4f}"
          f"   lineare {np.max(np.abs(x - x_lineare)):.4f}")
    print(f"  SNR segmentale   mu-law {snr_segmentale(x, x_mulaw):.1f} dB"
          f"   lineare {snr_segmentale(x, x_lineare):.1f} dB")
```

```text
nota che sfuma:
  errore massimo   mu-law 0.0201   lineare 0.0039
  SNR segmentale   mu-law 36.8 dB   lineare 26.3 dB
nota tenuta:
  errore massimo   mu-law 0.0212   lineare 0.0039
  SNR segmentale   mu-law 38.4 dB   lineare 48.3 dB
```

Con la compansione l'errore massimo di ricostruzione resta attorno
all’$1\%$ dell'escursione picco-picco: il segnale sta in $[-1, 1]$, per cui
l'escursione è 2 e l'errore $0{,}0201$. Un solo byte per campione basta dunque
a ricostruire l'onda quasi intatta.

Sull'errore *massimo*, però, la quantizzazione lineare è cinque volte migliore
($0{,}0039$ contro $0{,}0201$), perché la $\mu$-law concentra i suoi gradini
sulle ampiezze piccole e lascia gradini più larghi sui picchi. Il compromesso
è voluto, e mostra i limiti di una singola metrica: l'errore massimo peggiora,
eppure il suono migliora.

Lo mostra il confronto per finestre, misurato dall’**SNR segmentale**: il
rapporto segnale/rumore calcolato su spezzoni di $20$ ms e poi mediato, che
quindi pesa allo stesso modo i tratti forti e quelli deboli. Sulla nota che
sfuma l'SNR segmentale premia la $\mu$-law di dieci decibel, tutti guadagnati
sulle code sommesse, dove la quantizzazione lineare sommerge il suono nel
rumore di quantizzazione.

Il vantaggio dipende dal segnale più che dal metodo, come mostra la nota
tenuta. Qui ogni finestra da $20$ ms porta la stessa energia, e nessuna cade
nel quasi silenzio, dove la $\mu$-law guadagnava. I gradini fitti sulle
ampiezze piccole non servono più, e il confronto si ribalta di altrettanto:
dieci decibel a favore della quantizzazione lineare. Sul parlato, ricco di code
sommesse, prevale invece la $\mu$-law, ed è per questo caso che la telefonia
l'ha adottata.

WaveNet si ferma a $8$ bit per una ragione, dichiarata nell'articolo, che è
computazionale prima che percettiva: una softmax su $256$ classi è trattabile,
mentre una softmax sui $65\,536$ livelli dei $16$ bit non lo è. Sul parlato la
compansione rende quasi impercettibile la perdita dovuta a questa riduzione.

I successori ad alta fedeltà tornano ai $16$ bit, ma per strade diverse.
Parallel WaveNet abbandona la softmax e modella il campione con una miscela di
logistiche discretizzata (una densità continua integrata su ciascun livello),
che non richiede una classe per ogni livello. WaveRNN
{cite}`kalchbrenner2018efficient` mantiene invece la softmax e la sdoppia: una
sugli $8$ bit più significativi (la parte *grossolana*) e una sugli $8$ meno
significativi (la parte *fine*), condizionata alla prima. Al posto di una
distribuzione da $65\,536$ classi ne usa così due da $256$.

`````

## Generare token audio, da Jukebox ad AudioLM

Il limite di WaveNet è il numero di passi: uno per campione, sedicimila al
secondo. Si può invece predire un'unità più «densa» del campione grezzo, un
token che riassume diversi millisecondi di suono. Questa unità viene dai
{doc}`codec neurali <codec-neurali>`, autoencoder addestrati a comprimere la
forma d'onda in una sequenza *corta* di token discreti e a ricostruirla da
quei token: con la loro quantizzazione l'audio diventa qualche centinaio di
simboli al secondo, invece di decine di migliaia di campioni.

La velocità della generazione dipende dal numero di passi che vanno eseguiti
uno dopo l'altro. Consideriamo il codec di MusicGen, il generatore di musica
da testo. È EnCodec riaddestrato sulla musica a 32 kHz e, rispetto alla
versione vista con i codec neurali, divide il suono in 50 frame al secondo
invece di 75 e per ogni frame produce quattro token invece di otto. I quattro
token di un frame non vengono generati uno dopo l'altro: grazie a un
accorgimento che sfalsa i flussi di token come le voci di un canone, il
modello ne produce quattro a ogni passo. I passi in sequenza sono quindi una
cinquantina per ogni secondo di musica, contro i 16.000 di WaveNet, cioè
trecentoventi volte di meno.

Questo rapporto non va preso alla lettera, perché un passo di Transformer
richiede molto più calcolo di un passo di WaveNet, e il guadagno reale non è di
trecentoventi volte. A ridursi così tanto è però il numero dei passi da fare
uno dopo l'altro, ed è questa la differenza fra una strada percorribile e una
che non lo è.

Una volta ridotto l'audio a token, la generazione cambia natura. Non serve più
una rete progettata apposta per le onde: basta un Transformer che produca i
token in sequenza, e il *decoder* del codec li ritrasforma poi in suono.

Il Transformer produce i token nel modo già visto per il testo: predice il
token successivo, lo aggiunge all'ingresso insieme a tutti i precedenti, e
ripete. Questo procedimento si chiama generazione autoregressiva, ed è lo
stesso dei grandi modelli di linguaggio (gli LLM, *large language model*).

La {numref}`fig-generare-token-audio` mostra l'intero percorso, dal suono ai
token e dai token di nuovo al suono.

```{figure} ../figures/generare-token-audio.svg
:name: fig-generare-token-audio
:alt: Sopra, una forma d'onda entra nell'encoder del codec neurale e ne esce una fila corta di token numerati. Sotto, un Transformer continua la fila producendo token nuovi, evidenziati in terracotta, e il decoder del codec ritrasforma la fila in una forma d'onda nuova.
:width: 100%

Generare token, non campioni: il codec comprime il suono in pochi simboli al
secondo, il Transformer allunga la fila, e il decoder restituisce l'onda.
```

La via dei token ha un precursore. Già nel 2020 **Jukebox**
{cite}`dhariwal2020jukebox`, di OpenAI, riduceva la musica a token e li faceva
generare in sequenza da un Transformer. Arrivava così a produrre minuti interi
di canzone, voce compresa, anche se su quella durata la struttura del brano
perdeva coerenza.

Il sistema che porta il metodo a maturità è invece **AudioLM** (2022)
{cite}`borsos2023audiolm`, di Google, il cui titolo, *a Language Modeling
Approach to Audio Generation*, dichiara già il programma. Il suo contributo
principale è riconoscere che *un solo* tipo di token non basta: ne servono
due, uno che conservi la struttura del brano e uno che ne descriva il suono.

`````{tab} Elementare

Un musicista che scrive un brano ne abbozza prima la struttura: la melodia,
l'andamento, i punti in cui sale e quelli in cui scende (lo scheletro che
tiene insieme il pezzo dall'inizio alla fine). Solo dopo riveste lo scheletro di
*suono vero*: il timbro del pianoforte, il riverbero della sala, il modo in cui
una nota si spegne. Sono due lavori diversi, e conviene farli in quest'ordine:
se parti dal timbro senza una struttura, ti perdi in bei suoni che non portano
da nessuna parte.

AudioLM procede allo stesso modo, con due tipi di token. I primi, i token della
**struttura** (*semantici* nella terminologia dell'articolo), rappresentano lo
scheletro a lungo termine: che cosa viene detto o suonato, e in quale ordine.
Vengono da un modello che ha imparato ad ascoltare senza etichette, come
racconta {doc}`Imparare dal suono senza
etichette </Audio/rappresentazioni-auto-supervisionate>`, e le sue uscite
vengono poi ridotte a nomi di gruppo, come nell'alfabeto provvisorio di HuBERT.
In questo passaggio il timbro va quasi tutto perduto, e resta lo scheletro. I
secondi, i token del **suono** (gli *acustici*), aggiungono il dettaglio fine:
la voce precisa, il colore, la grana.

[Il modello genera prima la struttura, dall'inizio alla fine, e solo dopo la
riveste di suono]{.pt-matita}. Il risultato possiede insieme due qualità che,
con un solo tipo di token, si escludevano: la coerenza, perché il brano segue
un filo e non si perde dopo pochi secondi, e la fedeltà, perché suona come
audio vero e non come un'imitazione metallica.

Questo ordine ha però un limite: chi scrive lo scheletro non sente ancora il
timbro, e dopo lo scheletro non si ritocca più. Se una frase, pronunciata con
quella voce, richiedesse una pausa per respirare in un altro punto, chi la
riveste di suono non potrebbe spostarla, e metterebbe il suono sullo scheletro
così com'è.

`````

`````{tab} Superiore

La novità di AudioLM consiste nel combinare i **token semantici** di un modello
auto-supervisionato e i **token acustici** di un codec neurale, due famiglie
con ruoli complementari, in uno *schema di tokenizzazione ibrido*, come lo
chiama l'articolo. I token semantici provengono da un modello
auto-supervisionato della famiglia vista in {doc}`Imparare dal suono senza
etichette <rappresentazioni-auto-supervisionate>`, che nell'articolo è
w2v-BERT, affine a wav2vec 2.0 e HuBERT. Questi token catturano il contenuto
fonetico e la struttura a lungo termine, ma scartano gran parte del dettaglio
acustico. I token acustici vengono invece dal codec neurale SoundStream, e
codificano il segnale in modo da poterlo *ricostruire* fedelmente, con il
timbro, l'identità di chi parla e le condizioni di registrazione. La
generazione è gerarchica, e la cascata si può leggere come una fattorizzazione
della probabilità dell'audio:

$$
p(\text{audio}) \;\approx\;
\underbrace{\prod_{t} p\!\left(s_t \mid s_{<t}\right)}_{\text{struttura}}
\;\cdot\;
\underbrace{\prod_{t} p\!\left(a_t \mid a_{<t},\, \mathbf{s}\right)}_{\text{suono}},
$$

dove $\mathbf{s} = (s_1, s_2, \dots)$ sono i token semantici e
$\mathbf{a} = (a_1, a_2, \dots)$ quelli acustici. Un primo Transformer genera
l'intera sequenza semantica $\mathbf{s}$ (la struttura); un secondo genera la
sequenza acustica $\mathbf{a}$ *condizionata* a $\mathbf{s}$ (il suono).

Più precisamente, nell'articolo la fase acustica è a sua volta divisa in due
secondo i livelli della RVQ di SoundStream, che a $16$ kHz produce $50$ frame
al secondo con dodici codebook da $1024$ voci. Uno stadio *grossolano* genera
i primi quattro livelli ($2000$ bit/s). Uno stadio *fine* genera gli altri
otto, che portano il totale a $6000$ bit/s. Lo stadio fine si condiziona ai
token grossolani, non più ai semantici, e lavora su blocchi indipendenti di
tre secondi. In tutto la cascata comprende quindi tre Transformer.

Il segno $\approx$ si basa su due ipotesi, che l'articolo dichiara. Secondo la
prima, noto il passato semantico, i token semantici successivi non dipendono
dai token acustici passati: $p(s_t \mid s_{<t}, a_{<t}) \approx p(s_t \mid
s_{<t})$. Secondo la seconda, noti i token grossolani, quelli fini non
dipendono dai semantici. La cascata può fallire dove queste ipotesi non
valgono.

L'indice $t$, inoltre, scorre su due griglie temporali diverse. I token
semantici, ottenuti raggruppando in $1024$ gruppi le uscite di w2v-BERT, sono
$25$ al secondo ($250$ bit/s), mentre quelli acustici sono $50$: le sequenze
$\mathbf{s}$ e $\mathbf{a}$, quindi, non sono allineate elemento per elemento.

I token semantici e quelli acustici si separano perché i due obiettivi sono in
conflitto. Predire direttamente i token acustici darebbe fedeltà, ma senza una
guida a lungo termine la generazione perde coerenza dopo pochi secondi;
predire solo i token semantici darebbe coerenza, ma un suono povero. [La
cascata mette la coerenza a monte e la fedeltà a valle, e ottiene così
entrambe]{.pt-matita}. AudioLM lo dimostra continuando sia il parlato sia
brani di pianoforte a partire da pochi secondi di registrazione, e mantenendo
l'identità e lo stile del frammento iniziale.

`````

## Testo → musica: MusicGen

AudioLM genera *continuazioni*: riceve l'inizio di un brano e lo prosegue.
Generare musica a partire da una descrizione scritta è un problema diverso.
**MusicLM** {cite}`agostinelli2023musiclm`, di Google (gennaio 2023), lo
affronta guidando la cascata di AudioLM con MuLan, un modello che rappresenta
musica e testo nello stesso spazio. In addestramento la cascata riceve il
vettore che MuLan ricava dall'audio stesso; in uso riceve il vettore ricavato
dalla descrizione. In questo modo, per addestrarla non servono brani corredati
di una descrizione. Il risultato è musica a 24 kHz che resta coerente per alcuni
minuti.

**MusicGen** {cite}`copet2023simple`, di Meta (giugno 2023), risolve lo stesso
problema con un singolo Transformer autoregressivo, senza la cascata di
AudioLM, e il titolo del lavoro (*Simple and Controllable Music Generation*)
rivendica questa semplicità. Il Transformer, condizionato da una descrizione
testuale, genera i token di un codec, EnCodec.

Guidare una generazione con una descrizione scritta si dice **condizionare**,
e la stessa tecnica si ritrova nei modelli di diffusione. La descrizione («un
riff di chitarra elettrica anni Settanta, ritmo incalzante») viene tradotta in
numeri da un modello che elabora il testo. Questi numeri restano a
disposizione del modello per tutta la generazione, e orientano i token
prodotti verso ciò che è stato richiesto. MusicGen deve poi risolvere un
problema che nasce dal codec, e la soluzione è la parte ingegnosa del lavoro.

`````{tab} Elementare

Per comprimere bene la musica, un codec non descrive ogni istante con un solo
token, ma con una pila di token. Il primo dà un abbozzo grezzo del suono, il
secondo corregge l'errore del primo, il terzo affina ancora, come un pittore
che parte da una macchia di colore e la ripassa più volte per avvicinarsi alla
tinta giusta. Per la qualità è una buona idea; per chi genera è un problema,
perché a ogni istante non c'è *un* token da indovinare, ma quattro
sovrapposti. Quattro è il numero scelto da MusicGen: con più token il suono
sarebbe più fedele, ma ci sarebbero più token da generare, e con meno token
accadrebbe il contrario.

Metterli in fila uno dopo l'altro renderebbe la sequenza quattro volte più
lunga e la generazione lentissima; produrli tutti insieme, in un colpo solo,
vorrebbe dire ignorare che il secondo dipende dal primo.

MusicGen adotta una via di mezzo, ripresa da lavori precedenti sui token del
parlato. Per capirla bisogna guardare *che cosa vede* ciascun token nel
momento in cui viene prodotto.

L'idea è **sfalsare** i quattro flussi di un passo l'uno rispetto all'altro,
come le voci di un canone, che entrano una dopo l'altra. A ogni passo il
modello emette ancora quattro token in un colpo solo: il primo token
dell'istante attuale, il secondo dell'istante precedente, il terzo di due
istanti prima e il quarto di tre. Al passo 5, ad esempio, escono il primo
token dell'istante 5, il secondo del 4, il terzo del 3 e il quarto del 2.
L'istante 2 è completo soltanto ora, tre passi dopo l'uscita del suo
primo token. [Così il secondo token dell'istante prima può guardare il primo
di quello stesso istante, già uscito un passo fa]{.pt-matita}.

Una semplificazione resta, ma spostata dove pesa meno. I quattro token che
escono nello stesso passo vengono ancora scelti ciascuno senza guardare gli
altri tre; ora però appartengono a istanti diversi, e il legame che contava,
quello fra i token di uno stesso istante, è conservato. La sequenza, d'altra
parte, si allunga soltanto di tre posizioni in coda, il tempo che serve
all'ultimo flusso per recuperare il suo ritardo, invece di diventare quattro
volte più lunga.

`````

`````{tab} Superiore

EnCodec usa la quantizzazione vettoriale residua (RVQ): ogni frame è
codificato da $N$ codebook in cascata (la $N$ della sezione sui codec), e
ciascun codebook quantizza il *residuo* lasciato dai precedenti. Di
conseguenza a ogni passo temporale $t$ non corrisponde un token, ma $N$ token
paralleli $(c_t^1, \dots, c_t^N)$. Nella configurazione di base di MusicGen
$N = 4$, con codebook da $2048$ voci (undici bit ciascuno, e non dieci come nel
codec gemello a 24 kHz).

Un modello autoregressivo deve allora stabilire in quale ordine percorrere
questa griglia tempo × codebook. Le due strade più ovvie si scartano per
ragioni opposte. La linearizzazione completa ($c_1^1, c_1^2, c_1^3, c_1^4,
c_2^1, \dots$) è quella che nell'articolo ottiene i punteggi migliori, ma
moltiplica per $N$ la lunghezza della sequenza, e quindi per $N^2$ il costo
dell'attenzione, che è quadratico. La predizione totalmente parallela, che
produce tutti gli $N$ token di un frame in un colpo, è veloce ma presuppone che
i codebook siano indipendenti, il che è falso, perché il residuo dipende per
costruzione da ciò che lo precede.

MusicGen adotta invece un **pattern di interleaving** dei codebook, e in
particolare uno schema a **ritardo** (*delay*) che sfasa i flussi di un passo
l'uno rispetto all'altro: al tempo $t$ il modello predice
$c_t^1, c_{t-1}^2, c_{t-2}^3, c_{t-3}^4$. In questo modo [ogni token può
condizionarsi ai codebook di livello inferiore già emessi, e la sequenza
cresce solo di poche posizioni invece che di un fattore $N$]{.pt-matita}. Con
$T$ frame i passi sono $T + N - 1$, invece degli $N T$ della linearizzazione:
trenta secondi a $50$ Hz diventano $1500$ passi più tre.

Il bitrate nominale del codec è il prodotto del numero dei codebook, dei bit di
ciascun codebook e dei frame al secondo:
$N \log_2 K\, f_r = 4 \cdot 11 \cdot 50 = 2200$ bit/s, contro i $6000$ di
EnCodec a $24$ kHz con otto codebook.

Il testo entra come condizionamento: la descrizione, codificata da un encoder
testuale (un T5), guida il Transformer attraverso la cross-attention, così come
un prompt guida un generatore di immagini a diffusione. L'aderenza alla
descrizione è rafforzata dalla *classifier-free guidance*. In addestramento il
testo viene rimosso con probabilità $0{,}2$, in modo che lo stesso modello
impari a generare anche senza descrizione. In uso i logit ottenuti nei due modi
si combinano come $\mathbf{o} = \mathbf{o}_{\varnothing} + w\,(\mathbf{o}_{c} -
\mathbf{o}_{\varnothing})$, dove $\mathbf{o}_c$ e $\mathbf{o}_{\varnothing}$
sono i logit con e senza testo e $w = 3$ è la scala della guida. Questa scala
allontana la scelta da ciò che il modello genererebbe senza descrizione più di
quanto farebbe il solo modello condizionato. Si campiona infine fra i 250 token
più probabili.

Il modello si valuta con la FAD, calcolata sugli embedding di VGGish, un
classificatore audio; con la divergenza KL fra le etichette che un
classificatore addestrato su AudioSet assegna ai brani veri e a quelli
generati; con un punteggio CLAP di aderenza al testo; e con i voti di
ascoltatori umani sulla qualità complessiva e sulla pertinenza alla descrizione
{cite}`copet2023simple`. La FAD e la KL misurano lo scarto dai brani veri e si
minimizzano; il punteggio CLAP e i voti si massimizzano. Nessuna delle misure
automatiche sostituisce l'ascolto, e i valori di lavori diversi si possono
confrontare soltanto se sono calcolati sullo stesso insieme di prova.

`````

## Lo spartito invece del suono

I sistemi visti finora generano suono: direttamente l'onda, oppure token che
un decoder trasforma in onda. Esiste però una seconda strada, più vecchia e
molto più leggera, che genera lo **spartito**, cioè le istruzioni per suonare e
non la registrazione. Tre minuti di musica registrati senza compressione
occupano circa trenta milioni di byte ($44\,100$ misure al secondo come su un
CD, due byte ciascuna, due canali per lo stereo); gli stessi tre minuti scritti
come note ne occupano qualche decina di migliaia. Chi sceglie questa strada
chiede alla rete di inventare la musica e affida il timbro a uno strumento,
reale oppure campionato (registrato nota per nota e ricomposto dal
computer).

Il formato usato su questa strada è il **MIDI**, che esiste dal 1983 e non
contiene audio, ma soltanto messaggi del tipo «premi il tasto SOL, con questa
forza» e «rilascia il tasto SOL». Un pianoforte elettrico esegue questi
messaggi; un computer li rappresenta, di solito, come una griglia in cui il
tempo scorre in orizzontale e l'altezza delle note cresce in verticale. Questa
griglia si chiama **piano roll**, dal rotolo di carta perforata delle pianole
meccaniche di inizio Novecento, in cui i fori erano le note e la carta
scorreva.

La difficoltà sta nel mettere la musica in sequenza: un modello che predice il
token successivo richiede una fila di simboli, uno dopo l'altro, ma la musica
non è una fila.
In un accordo, ad esempio, tre note iniziano insieme e ciascuna ha la propria
durata; la linea del basso tiene una nota lunga, mentre quella acuta ne suona
otto. Ognuna di queste linee si chiama **voce**, anche quando la suona uno
strumento e non qualcuno che canta. Il problema tecnico di questa strada è
come disporre più voci su una riga sola, e le risposte sono due.

`````{tab} Elementare

La prima risposta è **fotografare**. Si divide il tempo in istanti tutti
uguali, ad esempio un sedicesimo di battuta ciascuno, e per ogni istante si
scrive che cosa sta suonando ciascuna voce. Ne risulta una tabella, con una
riga per istante e una colonna per voce. La tabella si srotola poi istante
dopo istante, e si ottiene la fila. Il metodo funziona, ed è la soluzione più
semplice da programmare.

Questa soluzione ha però due difetti, che si scoprono tardi. Il primo è che una
fotografia dice che cosa sta suonando, ma non che cosa è appena cominciato. Ad
esempio, un SOL tenuto per una battuta intera e lo stesso SOL suonato due volte
di seguito producono la stessa sequenza di fotografie, mentre all'orecchio sono
due cose diverse. Un rimedio esiste, un simbolo che dica «questa nota sta
continuando», ma è un simbolo in più da imparare e lascia intatto il secondo
difetto.

Il secondo difetto è che gli istanti sono necessariamente tutti uguali, quindi
la griglia stabilisce in anticipo quali durate si possono scrivere. Per
scrivere una terzina (tre note nello spazio di due) bisogna dividere il
tempo in istanti più brevi, e la fila si allunga per tutta la musica, anche
nelle battute che non contengono nessuna terzina.

La seconda risposta è **raccontare** invece di fotografare: si scrive che cosa
accade, e non che cosa c'è, con frasi come «parte il SOL», «finisce il
SOL», «aspetta mezzo secondo». Tre tipi di frase bastano per scrivere qualunque
polifonia (la musica a più voci): due note che partono insieme sono
semplicemente due frasi consecutive, senza un'attesa in mezzo.

Così il primo difetto scompare, perché «comincia» e «sta suonando» sono ora due
cose diverse e si scrivono in modo diverso. Anche il secondo si attenua, perché
l'attesa è un numero scritto accanto agli eventi: la fila si allunga solo dove
accade qualcosa, invece di infittirsi per tutta la musica. C'è posto anche
per un quarto tipo di frase, che dice *come* si suona invece di *che
cosa*: «da qui in poi più forte».

Si perde però qualcosa che la griglia forniva senza bisogno di chiederlo: il
battere, cioè i colpi forti, quelli che si seguono battendo il piede. Nella
tabella ogni casella cadeva su un punto preciso della battuta; in una fila di
attese misurate in millisecondi, invece, la battuta non è scritta da nessuna
parte, e il modello deve ricavarla dai numeri. Per la musica a ritmo regolare,
come il pop, questo non basta, e chi la genera reintroduce il battere nella
fila con eventi che dicono «qui comincia una battuta» e «siamo al terzo
sedicesimo».

`````

`````{tab} Superiore

Le due risposte corrispondono a due tipi di codifica: una codifica **di stato**
e una codifica **di evento**.

Nella codifica di stato, la *griglia*, il tempo è discretizzato in $T$ passi,
e a ogni passo si registra l'altezza suonata da ciascuna delle $V$ voci: la
sequenza è la serializzazione di una matrice $T \times V$ e ha lunghezza
$T \cdot V$. Questa codifica è ambigua sugli attacchi. Una nota tenuta per
$2k$ passi e due note uguali da $k$ passi ciascuna producono la stessa
matrice; la mappa dalla musica alla sequenza, quindi, non è iniettiva, e
nessun modello addestrato su questa codifica può imparare la distinzione, che
nei dati non è più presente.

Il rimedio consueto è un simbolo dedicato di *hold*, oppure un canale separato
per gli attacchi, che però allarga il vocabolario. Resta un secondo difetto: il
passo $\Delta t$ va fissato a priori e vincola l'insieme delle durate
rappresentabili, e ammettere le suddivisioni ternarie richiede un $\Delta t$
tre volte più fine, quindi sequenze tre volte più lunghe, per un'attenzione il
cui costo è quadratico nella lunghezza.

Nella codifica di evento si emette invece una sequenza di istruzioni.
L'alfabeto di riferimento è quello di Oore e colleghi {cite}`oore2018time`. I
numeri che seguono sono quelli della variante usata dal Music Transformer
{cite}`huang2019music`: $128$ eventi `NOTE_ON` (uno per altezza MIDI), $128$
`NOTE_OFF`, $100$ `TIME_SHIFT` (avanzamenti da $10$ ms a un secondo, a passi di
$10$ ms) e $32$ livelli di `VELOCITY`, per un totale di $388$ simboli. Nel MIDI
la *velocity* non indica la velocità dell'esecuzione ma la *forza* con cui il
tasto è premuto, e il suo valore vale per le note che seguono. Nella versione
di Oore i passi erano da $8$ ms, quindi gli avanzamenti erano $125$ e i simboli
$413$ in tutto.

Con questo alfabeto la polifonia non richiede strutture aggiuntive, perché
eventi consecutivi senza `TIME_SHIFT` in mezzo sono simultanei; le durate si
ricavano sommando i `TIME_SHIFT` fra il `NOTE_ON` e il `NOTE_OFF` di ogni nota;
e l'espressività (la dinamica, i micro-ritardi dell'esecuzione) entra nello
stesso alfabeto invece di richiedere un canale separato.

Sulle esecuzioni pianistiche della Piano-e-Competition, un minuto di musica a
risoluzione di $10$ ms richiede circa $2000$ eventi, contro i $6000$–$18\,000$
di una griglia fissa che rappresenti gli stessi attributi espressivi
{cite}`huang2019music`. D'altra parte, la lunghezza della sequenza non è più
proporzionale alla durata, ma alla densità di eventi: un passaggio
virtuosistico occupa molti più token di una nota lunga, e la finestra di
contesto si riempie in modo non uniforme.

Un secondo limite è più sottile. Con il solo `TIME_SHIFT` il metro non compare
da nessuna parte, e sulla musica a metro regolare i modelli addestrati in
questo modo mantengono il tempo con meno precisione. Per questa ragione la
codifica **REMI** del *Pop Music Transformer* {cite}`huang2020pop` sostituisce
gli avanzamenti liberi con coppie `Bar`/`Position` su una griglia di
sedicesimi, e rende esplicita la durata di ogni nota. REMI resta un alfabeto
di eventi, che rappresenta il metro senza tornare alla griglia.

`````

I due difetti della griglia si possono verificare con due funzioni brevi.
Prendiamo due battute identiche tranne che per una nota, tokenizziamole in
entrambi i modi e contiamo i token. Per leggibilità, nel codice le attese sono
espresse in sedicesimi invece che in millisecondi: cambia l'unità di misura,
non il meccanismo.

```python
# Due battute uguali in tutto tranne una nota. Sotto, un DO grave tenuto per
# tutta la battuta; sopra, un SOL: nel primo caso tenuto anch'esso, nel secondo
# ribattuto a meta'. All'orecchio sono due cose diverse.
# Una nota e' (altezza MIDI, istante d'inizio, durata); i tempi in sedicesimi.
tenuta    = [(67, 0, 16), (48, 0, 16)]              # SOL tenuto per 16 sedicesimi
ribattuta = [(67, 0, 8), (67, 8, 8), (48, 0, 16)]   # SOL suonato due volte

def a_griglia(note, passi=16, voci=2):
    """Fotografia: per ogni istante l'altezza che ciascuna voce sta suonando."""
    griglia = [[0] * voci for _ in range(passi)]     # 0 = silenzio
    scala = passi // 16                              # quanti passi vale un sedicesimo
    for altezza, inizio, durata in note:
        v = 0 if altezza >= 60 else 1                # voce acuta / voce grave
        for t in range(inizio * scala, (inizio + durata) * scala):
            griglia[t][v] = altezza
    return [x for riga in griglia for x in riga]     # srotolata istante per istante

def a_eventi(note):
    """Ricetta: che cosa accade, e quanto si aspetta fra un fatto e il successivo."""
    fatti = []
    for altezza, inizio, durata in note:
        fatti.append((inizio, f"NOTE_ON<{altezza}>"))
        fatti.append((inizio + durata, f"NOTE_OFF<{altezza}>"))
    sequenza, adesso = [], 0
    for istante, evento in sorted(fatti):
        if istante > adesso:
            sequenza.append(f"TIME_SHIFT<{istante - adesso}>")
            adesso = istante
        sequenza.append(evento)
    return sequenza

g1, g2 = a_griglia(tenuta), a_griglia(ribattuta)
e1, e2 = a_eventi(tenuta), a_eventi(ribattuta)

print(f"a griglia: {len(g1)} token ciascuno, e sono identici? {g1 == g2}")
print(f"a eventi:  {len(e1)} e {len(e2)} token, e sono identici? {e1 == e2}")
print(f"  tenuta    -> {' '.join(e1)}")
print(f"  ribattuta -> {' '.join(e2)}")
print(f"la stessa battuta, se la griglia deve reggere le terzine: "
      f"{len(a_griglia(tenuta, passi=48))} token invece di {len(g1)}")
```

```text
a griglia: 32 token ciascuno, e sono identici? True
a eventi:  5 e 8 token, e sono identici? False
  tenuta    -> NOTE_ON<48> NOTE_ON<67> TIME_SHIFT<16> NOTE_OFF<48> NOTE_OFF<67>
  ribattuta -> NOTE_ON<48> NOTE_ON<67> TIME_SHIFT<8> NOTE_OFF<67> NOTE_ON<67> TIME_SHIFT<8> NOTE_OFF<48> NOTE_OFF<67>
la stessa battuta, se la griglia deve reggere le terzine: 96 token invece di 32
```

Con la griglia le due battute producono trentadue token ciascuna, e le due
sequenze sono identiche: la griglia ha eliminato una differenza che qualunque
orecchio percepisce. Con gli eventi si ottengono invece cinque token contro
otto, e questa volta le sequenze sono diverse, perché la versione ribattuta
contiene un `NOTE_OFF<67>` seguito da un secondo `NOTE_ON<67>`, che nella
versione tenuta non c'è. Infine, per permettere alla griglia di scrivere
terzine, la battuta passa da trentadue a novantasei token, il triplo, e
l'allungamento riguarda tutta la musica, anche le battute senza terzine.

Questi totali mostrano il risultato finale, ma non come ci si arriva; la
{numref}`fig-spartito-in-fila` fa scorrere la battuta e mostra le due file che
crescono. La griglia si allunga di due caselle a ogni sedicesimo, che accada o
no qualcosa; la fila a eventi resta ferma per mezza battuta e poi aggiunge tre
token in un colpo solo, quando il SOL finisce e riparte. La lunghezza della
fila a griglia è proporzionale al tempo, quella della fila a eventi al
numero di cose che accadono: in quest'ultima un passaggio fitto di note
riempie la fila molto più in fretta di una nota lunga.

```{figure} ../figures/spartito-in-fila.svg
:name: fig-spartito-in-fila
:alt: In alto la battuta disegnata come rullo di pianola, con tre rettangoli: un DO grave lungo tutta la battuta e due SOL da mezza battuta ciascuno, separati da uno stacco a metà. Un cursore verticale la percorre da sinistra a destra. Sotto, la fila a griglia, due righe di sedici caselle (voce acuta e voce grave) con dentro l'altezza MIDI di ciò che sta suonando, trentadue in tutto. Più sotto la fila a eventi, otto scatole con i nomi dei token, raccolte nei tre istanti in cui accade qualcosa. A destra due contatori, che arrivano a trentadue e a otto.
:width: 92%

La stessa battuta scritta in tre modi. In alto il rullo (il *piano roll*): tre
rettangoli, il DO grave tenuto per tutta la battuta e i due SOL da mezza
battuta l'uno. In mezzo la fila a griglia, trentadue caselle, due per ogni
sedicesimo, con dentro l'altezza MIDI di ciò che quella voce sta suonando. In
basso la fila a eventi, otto scatole, raccolte nei tre istanti in cui accade
qualcosa. Nel MIDI ogni tasto porta un numero, e qui il SOL è il $67$ e il DO
grave il $48$. Nella riga della voce acuta i sedici `67` non portano nessuno stacco
a metà battuta: quello che il rullo mostra come due rettangoli separati, e che
fra gli eventi si legge come `NOTE_OFF<67>` seguito da `NOTE_ON<67>`, nella
griglia non c'è più.
```

Una volta disposta la musica in fila, il modello che predice il simbolo
successivo è quello del {doc}`capitolo sui
Transformer </Transformers/overview>`. Nella musica, però, l'attenzione ha
contato più che altrove. Lo dice già il titolo del lavoro che l'ha introdotta
in questo campo, *Music Transformer: Generating Music with Long-Term
Structure*, di Cheng-Zhi Anna Huang e colleghi (preprint del settembre 2018,
poi ICLR 2019) {cite}`huang2019music`. La musica è fatta di ritorni: un tema si
ripresenta dopo trenta secondi, e trenta secondi corrispondono a circa mille
simboli. Una rete ricorrente, che conserva un riassunto del passato e lo
aggiorna a ogni passo, a quel punto ha ormai dimenticato il tema; l'attenzione,
invece, può tornare a leggerlo, ed è questa la ragione per cui era nata, come
racconta lo stesso capitolo.

Il contributo tecnico del lavoro, tuttavia, riguarda l'implementazione:
l'attenzione relativa, che tiene conto della distanza fra i simboli, era già
stata pubblicata, ma nella forma originale non entrava in memoria.

La {numref}`fig-skew-attenzione-relativa` mostra, su una frase di quattro
parole, come il lavoro ha risolto il problema.

```{figure} ../figures/skew-attenzione-relativa.svg
:name: fig-skew-attenzione-relativa
:alt: Due tabelle di quattro righe per quattro colonne, affiancate. A sinistra, «quello che si calcola»: ogni riga è una parola e ogni colonna una distanza, e tutte e quattro le righe portano gli stessi numeri 3, 2, 1, 0 da sinistra a destra. Una freccia in mezzo dice che ogni riga scivola a sinistra di una casella in più di quella sotto, mentre l'ultima resta ferma. A destra, «quello che serve»: ogni colonna è adesso una posizione della frase, sulla diagonale c'è ovunque lo zero, cioè la parola stessa, e a sinistra della diagonale le distanze crescono verso il bordo (la quarta riga porta 3, 2, 1, 0). Le dieci caselle sotto la diagonale sono piene; le sei sopra sono tratteggiate e vuote, perché guardano avanti e la maschera causale le butta.
:width: 92%

Lo *skewing*, su una frase di quattro parole. A sinistra la tabella che si
calcola davvero: una riga per parola, e su ogni riga il punteggio che quella
parola dà a ciascuna distanza, sempre le stesse quattro. A destra la tabella
che serve, dove le colonne sono le posizioni della frase, e la si ottiene
facendo scivolare ogni riga di una casella in più di quella sotto, senza
calcolare niente di nuovo. Sulla diagonale finisce sempre la distanza 0, cioè
la parola stessa; le sei caselle sopra la diagonale guardano avanti, e la
maschera causale, che vieta a ogni parola di guardare quelle che vengono dopo,
le butta.
```


`````{tab} Elementare

L'idea già pubblicata era guardare *quanto indietro* nella fila si trova un
simbolo, invece del posto preciso che occupa. Per la musica è il modo giusto
di guardare, perché una battuta produce lo stesso effetto all'inizio o alla
fine del pezzo.

Nella forma in cui era stata scritta, però, l'idea richiedeva di conservare un
appunto per ogni coppia di simboli della fila, e ogni appunto era una lista di
qualche centinaio di numeri che descrive quanto i due simboli sono lontani. Con
brani da duemila simboli le coppie sono quattro milioni, e un quaderno con
tanti appunti non entra nella memoria della scheda grafica.

Huang e colleghi si accorgono che quasi tutti gli appunti sono copie: due
coppie alla stessa distanza, come il primo e il terzo simbolo o il decimo e il
dodicesimo, hanno lo stesso appunto. Basta conservarne uno per ogni
distanza, duemila in tutto, e calcolare con questi, per ogni simbolo, il
punteggio che dà a ciascuna distanza. In una tabella con una riga per simbolo,
i punteggi si fanno poi scorrere al posto giusto, spostando ogni riga di una
casella in più rispetto a quella che la segue. Il quaderno diventa duemila
volte più sottile, e il risultato è identico.

Resta un altro foglio grande, quello su cui il modello confronta ogni simbolo
con ogni altro, e nessuna delle due forme lo evita: per questo la fila non si
può allungare a piacere. Con la memoria liberata, però, il modello arriva a
brani di un minuto, attorno ai duemila simboli, in cui i temi ritornano.

`````

`````{tab} Superiore

L'attenzione relativa di Shaw e colleghi {cite}`shaw2018self` modula i logit
dell'attenzione con la distanza fra le posizioni, ma per farlo materializza un
tensore di rappresentazioni relative indicizzato su ogni coppia di posizioni,
che occupa in memoria $O(L^2 D)$. Per $L = 2048$ e $D = 512$, che sono la
lunghezza della sequenza e il $d_{\text{model}}$ del capitolo sui Transformer,
il tensore occupa $8{,}5$ GB per strato ($1{,}1$ GB per testa, con $H = 8$
teste e $D_h = d_k = 64$). Su una GPU da $16$ GB la massima lunghezza
addestrabile si ferma a $L = 650$.

Huang e colleghi osservano che i termini necessari si ottengono già da
$\mathbf{Q}\mathbf{E}_r^{\top}$, cioè dal prodotto fra le query e le sole $L$
rappresentazioni di distanza, e che per portare ogni logit al posto giusto
basta poi uno *skewing*: un riempimento seguito da un rimodellamento, che fa
scorrere ogni riga di una casella in più di quella sotto e lascia ferma
l'ultima. In formula, con $\mathbf{E}_r \in \mathbb{R}^{L \times D_h}$ che
contiene un vettore per ciascuna distanza $r \in \{-(L-1), \dots, 0\}$ (con la
maschera causale servono soltanto le distanze non positive),

$$
\mathrm{RelativeAttention}(\mathbf{Q}, \mathbf{K}, \mathbf{V}) =
\mathrm{softmax}\!\Big(\frac{\mathbf{Q}\mathbf{K}^{\top} + \mathbf{S}^{\mathrm{rel}}}{\sqrt{D_h}}\Big)\mathbf{V},
\qquad
\mathbf{S}^{\mathrm{rel}} = \mathrm{skew}\big(\mathbf{Q}\mathbf{E}_r^{\top}\big),
$$

dove lo skewing porta la colonna della distanza $r$ nella posizione assoluta
$j = i + r$ della riga $i$. A parità di risultato, il termine intermedio passa
da $O(L^2 D)$ a $O(L D)$, cioè da $8{,}5$ GB a $4{,}2$ MB per strato ($0{,}52$
MB per testa), e la lunghezza addestrabile sale a $L = 3500$
{cite}`huang2019music`. Il tempo di calcolo resta $O(L^2 D)$ in entrambe le
versioni, ma in pratica quella con lo skewing è sei volte più veloce a
$L = 650$. Nessuna delle due implementazioni, d'altra parte, evita la matrice
dei logit $L \times L$. Con $L = 2048$ il contesto copre circa un minuto di
esecuzione, e a questa lunghezza i ritorni tematici cominciano a essere
visibili al modello.

`````

La strada dello spartito non è in concorrenza con quella dei token audio,
perché non risponde alla stessa domanda. Lo spartito non fissa il timbro: al
più indica lo strumento, e il suono concreto dipende da chi lo esegue. In
compenso è leggibile, un musicista lo può correggere nota per nota, e la fila
da produrre ha una lunghezza dello stesso ordine di grandezza di quella dei
token audio. Un minuto di pianoforte
corrisponde ai circa duemila simboli del Music Transformer; un minuto con il
codec di MusicGen richiede dodicimila token, che però escono quattro per
volta, per cui i passi da eseguire sono tremila. I due contenuti restano
diversi, e il confronto vale come ordine di grandezza, non come misura.

Lo spartito resta in uso dove il risultato deve essere modificato
(accompagnamenti, composizione assistita, colonne sonore da rielaborare),
mentre per trasformare una frase scritta in una canzone si passa dai token
audio.

Il caso dello spartito vale anche oltre la musica: [la difficoltà non stava
nel modello, ma nel modo di mettere i dati in fila]{.pt-matita}. La stessa
domanda si ripresenta, con risposte diverse, ogni volta che a un modello che
predice il simbolo successivo si devono fornire dati che non sono testo.

## Diffusione, limiti aperti e copyright

Torniamo al suono. Anche qui la via dei token non è l'unica: esiste un secondo
filone, quello dei modelli di diffusione, nato per le immagini e trattato nel
{doc}`capitolo sui modelli di diffusione </ModelliDiffusione/overview>`. Qui
basta descriverlo a grandi linee, perché nell'audio è il termine di paragone
dei sistemi a token. Un processo *diretto* prende un dato reale e vi aggiunge
rumore gaussiano in molti piccoli passi, finché non resta che rumore; poi si
addestra una rete a percorrere il processo *inverso*, cioè a predire, a ogni
passo, il rumore da togliere.

Una volta addestrata la rete, si può partire da rumore puro e arrivare a un
dato nuovo, che nessuno ha mai visto. Sembra un paradosso: togliendo il rumore
dal rumore puro, non dovrebbe restare il nulla? Il paradosso si scioglie
guardando che cosa ha imparato la rete: non a cancellare, ma a produrre, a ogni
passo, una versione un po’ meno rumorosa di quella che riceve, usando ciò che
ha appreso dai brani reali. Il rumore di partenza è estratto a caso e determina
quale brano si otterrà: da un rumore diverso esce un brano diverso.

Anche con la diffusione si può richiedere un contenuto preciso, con lo stesso
condizionamento visto per MusicGen: la descrizione scritta viene tradotta in
numeri e passata alla rete a *ogni* passo del processo inverso, in modo che la
rete tolga il rumore nella direzione del riff di chitarra richiesto e non di
un altro. L'idea è la stessa, e cambia solo ciò che la descrizione orienta: nei
modelli a token orientava la scelta del token successivo, qui orienta il passo
successivo di rimozione del rumore.

Visto come funziona la diffusione e come la si guida, resta da stabilire su
quale rappresentazione lavora. Sull'onda grezza la diffusione è servita
anzitutto da vocoder, per trasformare uno spettrogramma in suono: è il
caso di DiffWave {cite}`kong2021diffwave` e WaveGrad {cite}`chen2021wavegrad`,
entrambi del 2021. Per generare a partire da una descrizione si lavora invece
su una rappresentazione compressa, il latente continuo di un autoencoder,
preso prima di qualunque arrotondamento in token. È la strategia della
diffusione latente, trasferita al suono: Stable Diffusion
{cite}`rombach2022high` la usa per generare immagini a partire da una frase
scritta.

AudioLDM {cite}`liu2023audioldm` (2023) applica la diffusione al latente di uno
spettrogramma mel, guidata da CLAP, un modello che rappresenta audio e testo
nello stesso spazio. Stable Audio {cite}`evans2024fast` (2024) la applica
invece al latente di un'onda, condizionandola anche alla durata, e arriva a
95 secondi di audio stereo a 44,1 kHz.

Rispetto ai token, la questione del numero di passi si presenta rovesciata. Un
modello a token esegue i passi della rete uno dopo l'altro, uno per ogni token
o, come MusicGen, per ogni gruppo di token; la diffusione esegue da pochi a
qualche centinaio di passi, ma ciascuno lavora su tutta la durata del brano, in
parallelo. [I due filoni coesistono, e quale dei due sia preferibile dipende
dal compito]{.pt-matita}.

Restano alcuni limiti aperti, almeno per i sistemi descritti qui. Il primo è la
coerenza a lungo termine, che è fragile. Un modello sa produrre un frammento
convincente, anche lungo, ma mantenere la struttura di un brano intero, con
temi che ritornano, uno sviluppo e una conclusione, è ancora difficile; i token
semantici e le gerarchie attenuano il problema senza risolverlo. Le canzoni
complete, con una voce che canta un testo sopra l'accompagnamento, lo rendono
ancora più arduo, e il
{doc}`capitolo sulla generazione di musica </GenerazioneMusica/overview>`
mette a confronto i sistemi che lo affrontano.

Ci sono poi i difetti tipici del suono generato, che prendono il nome di
**artefatti**: un timbro metallico che compare qua e là, attacchi delle note
impastati invece che netti, code di riverbero che non suonano come in una
stanza reale. Un orecchio allenato li riconosce, e nessuna misura automatica
li coglie tutti: come per i codec, il giudizio finale spetta all'ascolto.

La questione più importante, però, non è tecnica. I modelli che generano musica
imparano da enormi cataloghi di musica registrata, e questo solleva un problema
di copyright e di consenso, da cui sono nate cause legali sui dati di
addestramento. Lo stesso problema si ritrova per le immagini generate, nella
{doc}`sezione su Stable Diffusion </ModelliDiffusione/stable-diffusion>`, e per
la clonazione vocale, in quella sulla sintesi vocale. A chi appartiene un brano
generato «nello stile di» un artista che non ha mai dato il permesso e che non
riceve alcun compenso? Chi ha diritti sulla musica usata per l'addestramento?

Una registrazione della voce, poi, può essere un **dato biometrico** nel
senso del regolamento europeo sulla protezione dei dati. Lo diventa quando un
trattamento tecnico la usa per identificare una persona o per confermarne
l'identità, come avviene con un'impronta digitale. Per questo la clonazione
vocale, che riproduce un tratto con cui gli altri riconoscono e autenticano una
persona, solleva problemi che un brano generato non pone. Quanto alla musica,
lo stile di un musicista è il lavoro di una vita, e generarne un'imitazione a
comando incide sul sostentamento di chi produce quella musica. Su questi
punti le regole sono in gran parte ancora da definire.

`````{tab} Elementare

```{admonition} Da ricordare
:class: important
- WaveNet {cite}`oord2016wavenet` (2016) disegna l'onda un puntino alla volta,
  come su carta millimetrata, prendendo appunti accanto ai puntini: a ogni
  appunto raddoppia la distanza a cui guarda indietro, e con essa il tratto
  riassunto. Il suono è ottimo, ma i puntini sono sedicimila al secondo e vanno
  segnati uno dopo l'altro, quindi la generazione è lenta.
- Per scegliere ogni puntino fra sole $256$ possibilità (cioè in un byte),
  WaveNet sposta le tacche del righello: fitte dove il suono è debole, più rade
  dove è forte, così anche i sussurri vengono arrotondati con cura. Il singolo
  errore più grande peggiora di cinque volte, eppure il suono migliora, perché
  quell'errore cade dove c'è un colpo forte, che lo copre. Il vantaggio vale
  però per i suoni che alternano passaggi forti e sommessi, a cominciare dal
  parlato: su un suono che non cala mai di volume il righello a tacche uguali
  torna a essere il migliore.
- La svolta consiste nel generare token invece di disegnare puntini: un codec
  riassume il suono in poche centinaia di simboli al secondo, e un modello che
  predice il simbolo successivo, lo stesso che scrive testo, li produce in
  sequenza. Il codec li ritrasforma poi in suono.
- AudioLM {cite}`borsos2023audiolm` riconosce che servono due tipi di token,
  generati in quest'ordine: prima quelli della struttura (dove va il brano),
  poi quelli del suono (che timbro ha), come un musicista che prima abbozza lo
  scheletro e poi lo riveste di suono.
- MusicGen {cite}`copet2023simple` compone musica a partire da una
  descrizione scritta. A ogni istante il codec produce quattro token
  sovrapposti, e MusicGen li sfalsa di un passo l'uno rispetto all'altro, come
  le voci di un canone.
- Si può anche generare lo spartito invece del suono, e allora il problema
  difficile è uno solo: come disporre su una riga una musica in cui più note
  suonano insieme e ciascuna ha la sua durata. Fotografare istante per istante
  è semplice, ma ha due difetti: confonde una nota lunga con due note corte
  uguali, e obbliga a scegliere in anticipo quali durate esistono, perché per
  ammettere le terzine bisogna infittire la griglia per tutta la musica.
  Raccontare ciò che accade («parte il SOL», «finisce il SOL», «aspetta») non
  ha nessuno dei due difetti, ma perde il battere, che la griglia forniva fin
  dall'inizio: per la musica a ritmo regolare lo si rimette nella fila con
  eventi apposta.
- Il Music Transformer {cite}`huang2019music` porta nella musica l'attenzione
  che guarda *quanto indietro* si trova un simbolo invece del posto preciso
  che occupa, utile per i temi che ritornano dopo mezzo minuto. L'idea era già
  stata pubblicata, ma non entrava in memoria, perché teneva un appunto per
  ogni coppia di simboli. Basta invece un appunto per ogni distanza, in un
  quaderno duemila volte più sottile, facendo poi scorrere le righe al posto
  giusto. Con la memoria liberata si arriva a brani di un minuto.
- Per generare suono esiste anche una seconda strada, la diffusione: invece di
  scrivere token, si parte da rumore puro e lo si ripulisce un passo alla
  volta, finché non ne esce un suono.
- Restano problemi aperti: i brani lunghi perdono coerenza, rimangono difetti
  che un orecchio allenato percepisce, e soprattutto resta da stabilire a chi
  appartengano la musica su cui questi modelli hanno imparato e lo stile degli
  artisti che imitano.
```

`````

`````{tab} Superiore

```{admonition} Da ricordare
:class: important
- WaveNet {cite}`oord2016wavenet` (2016) genera l'onda campione per campione in
  modo autoregressivo, con convoluzioni causali dilatate (campo recettivo
  $R = 1 + B(2^J - 1)$, esponenziale negli strati di un blocco e lineare nel
  numero $B$ dei blocchi) e con l'ampiezza ridotta a $256$ livelli mediante la
  compansione $\mu$-law. La qualità è molto alta, ma con $16\,000$ passi
  sequenziali per secondo di audio a $16$ kHz la generazione è lenta.
- La svolta consiste nel generare token invece di campioni: un codec neurale
  comprime l'audio in una sequenza corta di simboli, che un Transformer
  produce come un LLM produce parole e che il decoder del codec ritrasforma poi
  in suono. Il guadagno sta nel numero di passi sequenziali: 50 al secondo con
  il codec di MusicGen, contro i 16.000 di WaveNet, un fattore ~300.
- AudioLM {cite}`borsos2023audiolm` usa due livelli di token in cascata per
  ottenere insieme coerenza e fedeltà: i semantici (struttura a lungo termine,
  da modelli auto-supervisionati, 25 al secondo) e gli acustici (dettaglio del
  suono, dal codec, 50 al secondo, generati in uno stadio grossolano e in uno
  fine). La fattorizzazione si basa su ipotesi di indipendenza condizionata,
  che l'articolo dichiara.
- MusicGen {cite}`copet2023simple` genera i token di EnCodec con un solo
  Transformer condizionato dal testo. A ogni istante il codec produce quattro
  token sovrapposti, e MusicGen li sfasa di un passo l'uno rispetto all'altro,
  come le voci di un canone ($T + N - 1$ passi invece di $N T$). Le
  alternative sono metterli tutti in fila, che dà i punteggi migliori ma
  moltiplica la sequenza per $N$, o produrli insieme trattandoli come
  indipendenti dentro lo stesso istante, che è veloce ma perde in qualità. Il
  testo entra per cross-attention, e la classifier-free guidance ne rafforza
  l'effetto.
- Nella generazione simbolica (MIDI, non audio) il problema centrale è la
  codifica. La *griglia* serializza una matrice $T \times V$, ma è ambigua
  sugli attacchi (una nota tenuta $2k$ e due note da $k$ danno la stessa
  matrice) e fissa $\Delta t$ a priori. La codifica a eventi
  {cite}`oore2018time`, nella variante del Music Transformer
  {cite}`huang2019music`, la sostituisce con $388$ simboli ($128$ `NOTE_ON`,
  $128$ `NOTE_OFF`, $100$ `TIME_SHIFT` a $10$ ms, $32$ `VELOCITY`): rappresenta
  senza ambiguità polifonia e attacchi, ha una lunghezza proporzionale alla
  densità di eventi e non rappresenta il metro, che REMI reintroduce fra gli
  eventi con `Bar`/`Position`. Il Music Transformer {cite}`huang2019music` vi
  applica l'attenzione relativa, con lo *skewing* che porta il termine
  intermedio da $8{,}5$ GB a $4{,}2$ MB per strato ($L = 2048$, $D = 512$; per
  testa, da $1{,}1$ GB a $0{,}52$ MB), e arriva a brani di un minuto.
- Accanto alla via dei token c'è la diffusione, che parte da rumore puro e lo
  ripulisce un passo alla volta finché non ne esce un suono: prima come
  vocoder sull'onda (DiffWave, WaveGrad), poi per generare da un testo sul
  latente di un autoencoder (AudioLDM, Stable Audio). Restano aperti la
  fragilità della coerenza a lungo termine, gli artefatti, una valutazione
  affidata all'ascolto e, soprattutto, le questioni di copyright e di consenso
  sulla musica di addestramento, sullo stile degli artisti e sulla voce, che
  può essere un dato biometrico.
```

`````

Resta la voce, che finora è comparsa solo come banco di prova (le ore di
parlato di wav2vec 2.0, le frasi di WaveNet) e mai come argomento. Nella musica
e nei suoni d'ambiente non esiste una continuazione giusta: si genera un brano,
e non c'è un brano «vero» con cui confrontarlo. Per la voce, invece, la catena
(onda, spettrogramma, token, e un modello che produce i token come produrrebbe
delle parole) serve in due direzioni molto diverse fra loro. Dalla voce al
testo esiste una risposta giusta, il testo che qualcuno ha pronunciato, e si
può contare quante parole vengono sbagliate: è il compito dei {doc}`modelli di
riconoscimento </SpeechRecognition/modelli-asr>`. Dal testo alla voce, come per
un brano, le risposte accettabili sono molte, tante quante le voci, i ritmi e
le intonazioni con cui si può pronunciare la stessa frase: è il compito della
{doc}`sintesi vocale </SpeechRecognition/sintesi-vocale>`. Sono i due temi del
{doc}`capitolo sul riconoscimento vocale </SpeechRecognition/overview>`, che
segue.