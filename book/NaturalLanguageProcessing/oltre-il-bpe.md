---
titolo_ricerca: "Oltre il BPE: WordPiece, SentencePiece e byte"
descrizione: "Che cosa viene dopo il Byte Pair Encoding: WordPiece,
  SentencePiece, i tokenizzatori a livello di byte e le conseguenze pratiche di
  queste scelte."
---
# Oltre il BPE: WordPiece, SentencePiece e i byte

## WordPiece: non il più frequente, il meno casuale

Il criterio della frequenza ha un limite, che si vede bene nell’{doc}`esempio
svolto </NaturalLanguageProcessing/tokenizzatori>` con le cinque parole. Lì BPE
ha fuso per prima la coppia `ss`, che è frequente soprattutto perché sono
frequenti le due lettere che la compongono: la `s` è una lettera molto comune, e
in italiano le doppie compaiono ovunque. Una coppia frequente, però, non è
necessariamente significativa. In quel corpus, ad esempio, la `a` compare *solo*
dopo la `b`: la coppia `ba` è meno frequente in assoluto (8 occorrenze, contro
le 25 della doppia *s*), ma le sue due lettere non si trovano vicine per caso.

Su questa osservazione si basa il criterio alternativo di **WordPiece**, nella
versione che si insegna di solito. L'algoritmo è stato introdotto da Mike
Schuster e Kaisuke Nakajima nel 2012, per la ricerca vocale in giapponese e in
coreano {cite}`schuster2012japanese`, ed è diventato noto anni dopo come il
tokenizzatore di BERT {cite}`devlin2019bert`. La sua struttura è identica a
quella di BPE: si parte dai caratteri e si fonde una coppia alla volta, finché
il vocabolario non raggiunge la dimensione stabilita. Cambia soltanto *quale*
coppia si sceglie. Nel lavoro originale è quella che fa crescere di più la
verosimiglianza del corpus. Il procedimento con cui Google ha addestrato il
vocabolario di BERT, però, non è mai stato pubblicato, e la versione che si è
diffusa in seguito ne è una ricostruzione: sceglie la coppia i cui simboli
compaiono insieme più spesso di quanto farebbero per caso. Soltanto questo
secondo criterio preferisce `ba`.

`````{tab} Elementare

In un giornale la parola «di» seguita da «un» compare di continuo, e non dice
niente: compare spesso soltanto perché sono due parole molto comuni. La coppia
«acqua minerale» è molto più rara, eppure ogni volta che leggi «minerale» la
parola prima è «acqua». La seconda coppia dice qualcosa; la prima è soltanto
rumore di fondo.

WordPiece, almeno nella versione che si insegna di solito, fa questa
distinzione. Invece di chiedersi «quante volte questi due pezzi compaiono
uno accanto all'altro?», si chiede «compaiono uno accanto all'altro più spesso
di quanto capiterebbe per caso?». Il calcolo è semplice: si conta quante volte
compare la coppia e si divide questo numero per il prodotto di quante volte
compare ciascuno dei due pezzi. Così un pezzo che compare dappertutto viene
penalizzato, e una coppia che lo contiene, per essere scelta, deve essere molto
frequente.

Con questo criterio, nel corpus delle cinque parole la prima fusione non è più
`ss` ma `ba`, e lo si verifica a mano con due divisioni. Nei 146 caratteri del
corpus la `s` compare 50 volte e la coppia `ss` 25: il punteggio è 25 diviso (50
per 50), cioè 0,01. La `b` compare 11 volte, la `a` 8 e la coppia `ba` 8: il
punteggio è 8 diviso (11 per 8), cioè circa 0,09, nove volte il precedente.

Il motivo è che la `s` è così diffusa che le sue coppie non sorprendono, mentre
la `a`, che compare sempre e soltanto dopo la `b`, le sta accanto con una
regolarità che non può essere una coincidenza. [BPE premia ciò che ricorre,
WordPiece premia ciò che sta insieme per una ragione]{.pt-matita}.

Questo criterio, però, misura quanto una coppia è sorprendente e non tiene conto
di quante volte la fusione verrà applicata. Torna al giornale, e supponi che
«acqua» compaia 40 volte e «minerale» 12, sempre dopo «acqua»: il punteggio
della coppia è 12 diviso (40 per 12), cioè 0,025. Prendi ora due parole che
nell'intero giornale compaiono due volte ciascuna, sempre una dopo l'altra, come
il nome e il cognome di una persona che il giornale cita in due righe e poi mai
più. Il loro punteggio è 2 diviso (2 per 2), cioè 0,5, venti volte quello di
«acqua minerale». Vince questa coppia, anche se unirla accorcia il giornale in
due punti soltanto, mentre unire «acqua minerale» lo accorcerebbe in dodici.

Lo stesso accade, in piccolo, nel corpus delle cinque parole, dove `et`, che
compare 5 volte, passa davanti a `ro`, che compare 14 volte. Il criterio
originale di WordPiece teneva conto anche del numero di applicazioni, e sulle
cinque parole avrebbe scelto ancora `ss`: unire le due *s* toglie dal corpus
venticinque pezzi con una sola fusione.

`````

`````{tab} Superiore

Nel lavoro originale, a ogni passo si aggiunge al vocabolario la fusione di due
unità esistenti che aumenta di più la verosimiglianza dei dati sotto il modello
di linguaggio. Nella forma in cui l'algoritmo si è poi diffuso, quel modello è
un **unigramma** (*unigram*): un modello che assegna a una segmentazione
$x = (x_1, \dots, x_n)$ la probabilità $P(x) = \prod_{i=1}^{n} p(x_i)$, con $p$
stimata come frequenza relativa. Sotto questo modello il guadagno di
log-verosimiglianza di una fusione si calcola ricontando i simboli dopo averla
eseguita. Quando la fusione consuma una piccola parte delle occorrenze dei due
simboli che unisce, il guadagno vale circa
$\mathrm{freq}(ab)\,\bigl(\mathrm{PMI}(a,b) - 1\bigr)$, dove $\mathrm{PMI}(a,b)$
è l’**informazione mutua puntuale** (*pointwise mutual information*) fra i due
simboli, calcolata con il logaritmo naturale. Il primo fattore dell'espressione
è la frequenza della coppia: il guadagno tiene quindi conto anche di *quante
volte* la fusione si applica.

L'implementazione con cui Google ha addestrato il vocabolario di BERT non è mai
stata pubblicata, e il criterio che si insegna di solito è una ricostruzione
ricavata dalla letteratura e proposta nel corso di Hugging Face sui
tokenizzatori. La libreria `tokenizers` della stessa Hugging Face non la usa: il
suo addestratore WordPiece fonde per frequenza, come BPE, e si limita ad
aggiungere il prefisso `##` ai token che non stanno all'inizio di una parola.
Rispetto al criterio originale, la ricostruzione elimina il peso dato dalla
frequenza della coppia e valuta il guadagno *per occorrenza*. Si ottiene così
un'euristica, ispirata alla verosimiglianza più che derivata da essa:

$$
(a^\star, b^\star) \;=\;
\arg\max_{(a,b)} \ \frac{\mathrm{freq}(ab)}{\mathrm{freq}(a)\cdot\mathrm{freq}(b)},
$$

dove $\mathrm{freq}(a)$ è il numero di occorrenze del simbolo $a$ nel corpus,
con la segmentazione del passo corrente, e $\mathrm{freq}(ab)$ è il numero di
occorrenze della coppia adiacente. Il punteggio è una trasformazione monotona
dell'informazione mutua puntuale (PMI). Passando dalle frequenze assolute a
quelle relative, infatti, il rapporto diventa $\frac{p(ab)}{p(a)\,p(b)}$ a meno
di un fattore che dipende soltanto dalla dimensione del corpus: tale fattore è
costante durante un singolo passo, e quindi non influisce sull’$\arg\max$.

Si noti che quel rapporto è l'esponenziale della PMI fra $a$ e $b$, che si
definisce come il logaritmo del rapporto stesso,
$\mathrm{PMI}(a,b) = \log \frac{p(ab)}{p(a)\,p(b)}$. Il rapporto vale $1$, e la
PMI vale zero, quando i due simboli compaiono insieme con la frequenza che
avrebbero per caso; vale più di $1$ quando tendono a comparire insieme più
spesso.

Applichiamo il punteggio al corpus giocattolo dell'esempio svolto, al primo
passo. Su 146 caratteri, le frequenze dei simboli sono `s` 50, `o` 44, `t` 14,
`r` 14, `b` 11, `a` 8, `e` 5, e per alcune coppie si ottiene:

| coppia | $\mathrm{freq}(ab)$ | $\mathrm{freq}(a)$ | $\mathrm{freq}(b)$ | punteggio |
|---|---|---|---|---|
| `b a` | 8 | 11 | 8 | **0,0909** |
| `e t` | 5 | 5 | 14 | 0,0714 |
| `t t` | 7 | 14 | 14 | 0,0357 |
| `r o` | 14 | 14 | 44 | 0,0227 |
| `s s` | 25 | 50 | 50 | 0,0100 |

La coppia più frequente in assoluto, `s s`, scende all'ottavo posto su dodici;
al primo posto sale `b a`, che ha un terzo delle occorrenze ma due componenti
rari. [Il denominatore agisce da correttivo: penalizza le coppie che devono la
loro frequenza alla diffusione dei simboli che le compongono]{.pt-matita}.

Il criterio originale, però, sulle stesse cinque parole non avrebbe scelto `ba`.
Per verificarlo si calcola, per ogni coppia, il guadagno esatto di
log-verosimiglianza sotto l'unigramma, ricontando i simboli dopo la fusione, e
lo si mette accanto al punteggio per occorrenza:

```python
import math
from collections import Counter

corpus = {"basso": 6, "bassotto": 2, "bosso": 3, "rosso": 9, "rossetto": 5}
parole = {p: tuple(p) for p in corpus}      # si parte dai caratteri


def conteggi(segmentate):
    """Occorrenze di ogni simbolo, pesate sulla frequenza delle parole."""
    c = Counter()
    for p, simboli in segmentate.items():
        for s in simboli:
            c[s] += corpus[p]
    return c


def log_verosimiglianza(segmentate):
    """Log-verosimiglianza sotto un unigramma a frequenze relative."""
    c = conteggi(segmentate)
    T = sum(c.values())
    return sum(n * math.log(n / T) for n in c.values())


def fondi(simboli, coppia):
    uniti, i = [], 0
    while i < len(simboli):
        if tuple(simboli[i:i + 2]) == coppia:
            uniti.append(simboli[i] + simboli[i + 1]); i += 2
        else:
            uniti.append(simboli[i]); i += 1
    return tuple(uniti)


def guadagno(coppia):
    """Di quanto cresce la log-verosimiglianza se si fonde la coppia."""
    dopo = {p: fondi(s, coppia) for p, s in parole.items()}
    return log_verosimiglianza(dopo) - log_verosimiglianza(parole)


c = conteggi(parole)
coppie = Counter()
for p, simboli in parole.items():
    for a, b in zip(simboli, simboli[1:]):
        coppie[(a, b)] += corpus[p]

print("coppia  freq  guadagno esatto  freq(ab)/(freq(a) freq(b))")
for (a, b), n in sorted(coppie.items(), key=lambda kv: -guadagno(kv[0])):
    print(f"{a + b:>6}  {n:>4}  {guadagno((a, b)):>15.2f}"
          f"  {n / (c[a] * c[b]):>26.4f}")
```

```text
coppia  freq  guadagno esatto  freq(ab)/(freq(a) freq(b))
    ss    25            32.19                      0.0100
    ba     8            24.56                      0.0909
    ro    14            18.61                      0.0227
    tt     7            18.39                      0.0357
    et     5            12.66                      0.0714
    as     8             9.03                      0.0200
    se     5             5.53                      0.0200
    to     7            -0.89                      0.0114
    bo     3            -2.77                      0.0062
    ot     2            -3.31                      0.0032
    so    20            -5.65                      0.0091
    os    17            -8.88                      0.0077
```

Il guadagno esatto indica ancora `ss`, con $32{,}19$ contro i $24{,}56$ di
`ba`. Fondere le due `s` fa sparire del tutto dal corpus il simbolo *s* e
accorcia il testo di 25 simboli: la verosimiglianza cresce così più che con
qualunque coppia sorprendente. La differenza sta nel peso: il criterio
originale pesa il guadagno per il numero di volte in cui la fusione si applica,
mentre la ricostruzione lo valuta per occorrenza, e per questo sceglie `ba`.
L'approssimazione $\mathrm{freq}(ab)\,(\mathrm{PMI} - 1)$, in questo caso, non
aiuta: vale quando la fusione consuma una piccola parte delle occorrenze dei
simboli che unisce, mentre la fusione di `ss` le consuma tutte.

Sul piano pratico, nell'implementazione resa popolare da BERT i token che non
stanno all'inizio di una parola portano il prefisso `##`: `bassetto`, ad
esempio, è scomposto in `bass` e `##etto`. In questo modo la ricomposizione non
è ambigua, perché `##etto` è un token diverso da `etto` a inizio parola: la
distinzione fra il token che apre una parola e quelli che la continuano è
scritta nel vocabolario, e non va ricostruita a valle. Il lavoro del 2012
otteneva lo stesso effetto con un marcatore di spazio attaccato alle unità.
BERT usa un vocabolario di circa $30\,000$ token costruiti in questo modo.

Anche la codifica è diversa. Quella implementazione non ripercorre una lista di
fusioni, ma applica una scansione greedy: a partire dall'inizio della parola,
prende ogni volta il prefisso più lungo presente nel vocabolario. È una
differenza sottile, ma a parità di vocabolario può produrre segmentazioni
diverse da quelle che darebbe l'applicazione di BPE. È diverso anche il
comportamento in caso di fallimento: se da un certo punto della parola nessun
prefisso appartiene al vocabolario, l'implementazione di BERT restituisce
`[UNK]` per la parola intera, e non soltanto per la parte mancante.

`````

## SentencePiece e i byte: togliere gli ultimi presupposti

BPE e WordPiece, così come li abbiamo descritti, presuppongono che il testo
arrivi già diviso in parole. Entrambi partono infatti da un dizionario parola
$\to$ frequenza, che va costruito prima, dividendo il testo in corrispondenza
degli spazi e della punteggiatura. In italiano e in inglese il presupposto non
crea problemi; in giapponese, in cinese e in thailandese è falso, perché in
queste lingue le parole non sono separate da spazi. Per quelle lingue serve un
segmentatore addestrato a parte, cioè un componente in più da mantenere e una
fonte in più di errori.

**SentencePiece**, presentato da Taku Kudo e John Richardson nel 2018
{cite}`kudo2018sentencepiece`, elimina questo presupposto nel modo più diretto:
tratta il testo non come una lista di parole, ma come un flusso grezzo di
caratteri, in cui lo spazio è un carattere come gli altri.

`````{tab} Elementare

Una collana è una fila di perline senza vuoti. Per infilarci la frase «il gatto
nero», al posto di ogni spazio si mette una perlina segnaposto, `▁` (una
barretta bassa, diversa dal trattino di sottolineatura), attaccata all'inizio
della parola che segue. Si ottiene `▁il▁gatto▁nero`, una fila senza
interruzioni, su cui BPE lavora esattamente come prima. In giapponese, dove gli
spazi non ci sono, non cambia niente: la fila era già senza interruzioni.

Quando si formano le perline nuove, però, di solito le barrette fanno da
confine: la fila resta intera, ma nessuna perlina può scavalcare una barretta, e
una perlina come `▁sul▁muro` si forma soltanto se lo si chiede esplicitamente.
Dove le barrette non ci sono, il tratto da esaminare è la frase intera, e la
lunghezza massima di una perlina si stabilisce a parte.

Per ricostruire la frase basta accostare le perline e mettere uno spazio al
posto di ogni barretta. Non servono regole per decidere dove lo spazio va e dove
no (prima di *gatto* sì, prima della virgola no, dopo l'apostrofo nemmeno), e la
frase torna com'era, apostrofi e punteggiatura compresi. Per la precisione,
torna com'era dopo la pulizia che si fa prima di infilarla, quella che ad
esempio riduce a uno solo due spazi consecutivi: quella pulizia non si può
annullare, tutto il resto sì.

Le perline si possono anche scegliere procedendo al contrario di BPE, ed è
questo il metodo che si usa se non si chiede altro. Invece di partire dalle
lettere e unirle, si parte da una scatola troppo piena, che contiene tutte le
perline che ricorrono nel testo con una certa frequenza, molte più di quelle che
servono. Ogni perlina ha un punteggio, e il punteggio di un modo di infilare una
parola è il prodotto dei punteggi delle sue perline. Se `gatt` vale 0,02 e `ino`
0,05, *gattino* infilata come `gatt`+`ino` vale 0,001; se `gat` vale 0,01 e
`tino` 0,02, infilata come `gat`+`tino` vale 0,0002. Il primo modo ha il
punteggio più alto, e vince.

I punteggi si ricavano dall'uso delle perline. Si infilano tutte le frasi del
testo in tutti i modi possibili, dando a ciascun modo un peso secondo il suo
punteggio, e si conta quanto è servita ogni perlina. Questi conteggi diventano i
nuovi punteggi, e si ricomincia finché i punteggi non smettono di cambiare.

A questo punto si cominciano a togliere perline. Per ogni perlina si valuta
quanto peggiorerebbero le collane del testo se mancasse, e a ogni passo si
elimina una parte di quelle di cui si sentirebbe meno la mancanza. Le perline di
una lettera sola si tengono sempre, perché senza di loro qualche frase non si
potrebbe più infilare. Si ripete il procedimento finché nella scatola non resta
il numero di perline stabilito in partenza.

Per infilare una parola nuova non si ripete nessuna fusione: fra tutti i modi di
infilarla si cerca quello con il punteggio più alto.

Poiché ogni modo ha il suo punteggio, durante l'addestramento si può anche
estrarre a sorte uno fra i modi migliori, dando più biglietti a quelli con il
punteggio più alto. Così il modello vede la stessa parola infilata in modi
diversi, invece di abituarsi a uno solo. Quanti biglietti in più ricevono i modi
migliori lo stabilisce un numero scelto prima di cominciare, un iperparametro:
se è molto alto vince quasi sempre il primo modo, se è molto basso tutti i modi
hanno quasi le stesse probabilità.

Resta però un problema: le perline sono fatte con le lettere già viste nel
testo, e le lettere e i simboli di tutte le scritture del mondo sono oltre
centomila: nessun corpus li contiene tutti. Basta un ideogramma raro, un simbolo
matematico o un'emoji uscita ieri, e al suo posto resta un `<UNK>`, lo stesso
vuoto già incontrato con `rossellini`.

Per risolverlo, guarda una perlina più da vicino. Anche quella che sembra una
lettera sola è fatta di una o più perline di base, che si chiamano byte e sono
quelle con cui un computer scrive qualunque cosa. Ne esistono 256 tipi, tanti
quante sono le combinazioni di otto caselle, ciascuna con zero o uno. Sono 256
in assoluto, non soltanto nei testi già visti, e nessuno li ha scelti. Un
ideogramma o un'emoji occupano più di un byte, ma sono sempre byte di quei 256
tipi. [Una scatola di partenza fatta di byte copre qualunque testo per
costruzione, e il simbolo «sconosciuto» non serve più]{.pt-matita}.

Lo svantaggio riguarda la lunghezza della collana. Una lettera accentata occupa
due byte, un ideogramma tre, un'emoji quattro. Se queste sequenze non ricorrono
abbastanza spesso da meritare una perlina propria, vanno infilate un byte alla
volta, e un solo ideogramma giapponese può richiedere più perline di un'intera
parola inglese. Il costo ricade sulle lingue che nel testo di partenza erano
poco rappresentate.

`````

`````{tab} Superiore

SentencePiece è insieme un formato e una libreria, e lo si esamina su due piani:
come tratta il testo in ingresso, e con quale algoritmo costruisce il
vocabolario.

Il primo piano riguarda la normalizzazione e la reversibilità. L'ingresso è
trattato come una sequenza Unicode in cui ogni spazio è sostituito dal
meta-simbolo `▁` (U+2581, LOWER ONE EIGHTH BLOCK), anteposto al segmento che
segue. Nella configurazione predefinita si applica la normalizzazione
`nmt_nfkc`, cioè lo standard NFKC integrato con regole per la traduzione
automatica, e gli spazi consecutivi vengono ridotti a uno solo. La decodifica
consiste nel concatenare i token e nel sostituire di nuovo il meta-simbolo con
lo spazio, e vale l'identità

$$
\mathrm{decode}\bigl(\mathrm{encode}(\mathrm{norm}(s))\bigr)
= \mathrm{norm}(s),
$$

dove $s$ è il testo grezzo e $\mathrm{norm}$ la normalizzazione scelta. Gli
autori chiamano questa proprietà tokenizzazione **lossless**, cioè senza
perdita. Nelle pipeline basate su tokenizzatori dipendenti dalla lingua non è
garantita, perché lì la detokenizzazione è affidata a una raccolta di regole ad
hoc.

Anche in SentencePiece, però, lo spazio resta un confine. Con l'impostazione
predefinita (`split_by_whitespace=True`) l'addestramento divide il testo sugli
spazi prima di contare, e nessun token attraversa un `▁`; soltanto disattivando
l'opzione compaiono token come `▁sul▁muro`. Per le lingue senza spazi la
«parola» diventa la frase intera, e il parametro `max_sentencepiece_length`
limita la lunghezza dei token.

Il secondo piano è l'algoritmo che costruisce il vocabolario. SentencePiece
offre BPE, ma la sua scelta predefinita è il modello unigram
{cite}`kudo2018subword`, che procede in senso opposto: parte da un vocabolario
candidato $V$ molto ampio e lo pota. A $V$ fissato, il modello è lo stesso
unigramma già incontrato con WordPiece, che assegna a una segmentazione
$x = (x_1,\dots,x_n)$ di una stringa la probabilità
$P(x) = \prod_{i=1}^{n} p(x_i)$. Qui, però, la verosimiglianza di una stringa
$s$ è la somma su tutte le sue segmentazioni possibili,
$P(s) = \sum_{x \in S(s)} P(x)$.

Le probabilità $p(x_i)$ si stimano con l'algoritmo EM, lo stesso usato per le
misture gaussiane nella {doc}`sezione su riduzione e
clustering </MachineLearning/riduzione-clustering>`. Qui la variabile nascosta,
quella che renderebbe facile la stima se fosse nota, è la segmentazione, e non
l'identità della componente. Dopo la stima si calcola, per ogni token, di
quanto calerebbe la verosimiglianza totale se lo si rimuovesse, e si tiene
soltanto la frazione più utile dei token (nel lavoro originale l’80%). I
caratteri singoli non si rimuovono mai, perché sono loro a garantire che ogni
stringa del corpus resti segmentabile.

Il vocabolario candidato di partenza è l'unione dei caratteri e delle
sottostringhe più frequenti del corpus, estratte con un array dei suffissi, e
la sua cardinalità deve essere molto maggiore di quella finale. Stima e
potatura si alternano finché il vocabolario non raggiunge la cardinalità
voluta. Una stringa nuova si segmenta scegliendo la segmentazione di massima
probabilità, che l'algoritmo di Viterbi trova in tempo lineare nella lunghezza
della stringa.

Due proprietà distinguono unigram da BPE. La prima è che unigram è un modello
probabilistico: dice quindi *quanto* una segmentazione è buona, e permette di
campionarne di alternative. Nella **subword regularization**
{cite}`kudo2018subword` si prendono le $l$ segmentazioni migliori e se ne estrae
una con probabilità proporzionale a $P(x)^{\alpha}$, dove $\alpha > 0$ regola
quanto la scelta si concentra: con $\alpha$ grande la scelta tende alla
segmentazione di Viterbi, con $\alpha$ piccolo si avvicina alla distribuzione
uniforme. Addestrare il modello su segmentazioni diverse della stessa frase
agisce come regolarizzazione. La seconda proprietà è che unigram non dipende da
un ordine di fusioni.

Un'ulteriore tecnica, che SentencePiece non ha inventato ma che si combina con
quelle descritte finora, è il **BPE a livello di byte** (*byte-level BPE*),
adottato da GPT-2 {cite}`radford2019language`. Qui BPE non si applica ai
caratteri Unicode, che sono oltre centomila e formerebbero un alfabeto di base
già proibitivo, ma alla codifica UTF-8 del testo. [L'alfabeto di base ha allora
esattamente $|\Sigma| = 256$ elementi, e il tasso di `<UNK>` è zero per
costruzione, su qualunque input]{.pt-matita}: testo, codice sorgente, perfino
dati binari.

Il limite di questa scelta è la lunghezza delle sequenze, soprattutto per le
lingue meno rappresentate nel corpus di addestramento del tokenizzatore. Un
carattere fuori dall'ASCII occupa da 2 a 4 byte, e se le sue sequenze di byte
non sono abbastanza frequenti da meritare una fusione, un singolo ideogramma può
richiedere più token di un'intera parola inglese.

Il vocabolario di GPT-2 conta 50 257 voci: i 256 byte, 50 000 fusioni e un
simbolo di fine testo. Prima delle fusioni, un'espressione regolare separa
lettere, cifre e punteggiatura, in modo che nessuna fusione attraversi due
categorie. Gli autori dichiarano un'eccezione: lo spazio che precede una parola
resta attaccato alla parola, e da qui derivano i token che cominciano con uno
spazio. Anche le contrazioni inglesi (`'s`, `'ll`, `'re`) vengono separate come
segmenti a sé.

SentencePiece può eliminare gli `<unk>` in un altro modo, con l'opzione
`byte_fallback`, che per impostazione predefinita è disattivata. Senza
l'opzione, i caratteri più rari, che insieme coprono l'ultimo $0{,}05\%$ del
corpus (`character_coverage=0.9995`), diventano `<unk>`. Con l'opzione attiva,
questi caratteri vengono invece codificati con i rispettivi byte, mentre per
tutto il resto il vocabolario continua a usare sotto-parole fatte di caratteri.

`````

## Quattro conseguenze che incontrerai davvero

Il tokenizzatore sembra un dettaglio della preparazione dei dati, ma le sue
scelte hanno conseguenze anche per chi usa un modello di linguaggio. Riguardano
i numeri, il costo delle lingue diverse dall'inglese, gli spazi e il
vocabolario.

Primo: i numeri vengono suddivisi in modo irregolare, e l'aritmetica ne risente.
Le fusioni si scelgono in base alla frequenza, e le cifre non fanno eccezione:
le sequenze numeriche comuni sul web (gli anni recenti, i numeri tondi, `100`,
`000`, le cifre singole) formano un token a sé, quelle rare no.

L'effetto si vede confrontando, con il tokenizzatore di GPT-2, alcuni numeri
quasi identici:

```python
from transformers import AutoTokenizer

gpt2 = AutoTokenizer.from_pretrained("gpt2")       # il tokenizzatore di GPT-2

for numero in [" 2021", " 2022", " 2023", " 2024"]:
    pezzi = [gpt2.decode([i]) for i in gpt2.encode(numero)]
    print(f"{numero.strip()}: {pezzi}")
```

```text
2021: [' 2021']
2022: [' 2022']
2023: [' 20', '23']
2024: [' 2024']
```

Dei quattro anni consecutivi, il 2023 è l'unico che non ha un token suo, e viene
diviso in `20` e `23`. Due numeri della stessa lunghezza sono così suddivisi in
modo diverso: la cifra delle migliaia, che negli altri anni sta dentro un token
unico, nell'anno diviso in due è la prima cifra del token `20`.

Per capire perché l'aritmetica ne risente, pensa a come si fa una somma in
colonna: si scrivono le unità sotto le unità e le decine sotto le decine, perché
ogni cifra vale secondo la posizione che occupa (è il *valore posizionale*).
Chiedere a un modello di sommare due numeri lunghi significa chiedergli di
incolonnare cifre che nella sua rappresentazione non sono allineate, perché i
numeri sono stati suddivisi secondo la frequenza delle sequenze e non secondo la
posizione delle cifre.

La suddivisione dei numeri non spiega tutti gli errori di calcolo dei modelli,
ma il peso del modo in cui i numeri sono rappresentati è stato misurato. Con i
numeri suddivisi in sotto-parole un modello non impara a sommare numeri di
cinque cifre, mentre se la posizione di ogni cifra viene indicata
esplicitamente arriva a sommare numeri di sessanta cifre
{cite}`nogueira2021investigating`. Inoltre, cambiare il verso in cui si
raggruppano le cifre sposta di parecchi punti le prestazioni aritmetiche dei
grandi modelli {cite}`singh2024tokenization`. Per questo vari tokenizzatori
recenti impongono la segmentazione delle cifre, una per una o a gruppi fissi di
tre, così da restituire al modello una griglia regolare.

Secondo: a parità di significato, un testo italiano richiede più token di un
testo inglese.

```{figure} ../figures/italiano-costa-piu-token.svg
:name: fig-italiano-token
:alt: "La stessa frase scritta in inglese e in italiano, una sopra l'altra, con i confini fra un token e l'altro marcati sopra ciascuna. In inglese, «The cat is on the table», le sei parole restano sei token interi. In italiano, «Il gatto sta sul tavolo», tre parole si spezzano: «gatto» in «g» e «atto», «sta» in «st» e «a», «tavolo» in «t», «av» e «olo», e i token diventano nove."
:width: 96%

Stessa frase, due conti diversi. Le parole italiane si frammentano perché il
vocabolario è stato costruito su un corpus in prevalenza inglese, e le
sottostringhe inglesi hanno occupato quasi tutti i posti.
```

I conteggi della {numref}`fig-italiano-token` sono reali, e le due frasi della
figura si possono ricontare con lo stesso tokenizzatore:

```python
for frase in ["The cat is on the table", "Il gatto sta sul tavolo"]:
    pezzi = [gpt2.decode([i]) for i in gpt2.encode(frase)]
    print(f"{len(pezzi)} token: {pezzi}")
```

```text
6 token: ['The', ' cat', ' is', ' on', ' the', ' table']
9 token: ['Il', ' g', 'atto', ' st', 'a', ' sul', ' t', 'av', 'olo']
```

La differenza ha due cause, indipendenti fra loro, che agiscono nello stesso
verso.

La prima è la composizione del corpus. Se il testo su cui il tokenizzatore è
stato addestrato è in prevalenza inglese, le fusioni più vantaggiose sono quelle
delle sequenze inglesi, e i posti del vocabolario vanno a loro. Le parole
italiane devono allora comporsi con i token disponibili, spesso pezzi di altre
parole, e per questo si frammentano.

La seconda è la morfologia. Una lingua flessiva come l'italiano moltiplica le
forme di una stessa parola: *gatto*, *gatta*, *gatti*, *gatte*, *gattino*,
*gattini* sono sei parole distinte, e ciascuna è più rara dell'inglese *cat*,
che le traduce quasi tutte. Una parola più rara ha meno probabilità di ottenere
un token suo.

Le conseguenze di questa differenza si misurano in tre modi.

- In denaro. I servizi che danno accesso a un modello di linguaggio fanno pagare
  in proporzione al numero di token. La stessa richiesta, scritta in italiano,
  costa di più che scritta in inglese, e la differenza dipende dal
  tokenizzatore: la frase della figura, suddivisa dal tokenizzatore di GPT-2,
  produce nove token contro sei, cioè la metà in più. Con tokenizzatori più
  recenti il rapporto si riduce, ma su testi tradotti in molte lingue Petrov e
  colleghi misurano differenze di lunghezza che arrivano a quindici volte
  {cite}`petrov2023language`, e Ahia e colleghi ne concludono che per molte
  lingue si paga di più per ottenere risposte peggiori {cite}`ahia2023all`.
- In spazio occupato. Un modello può elaborare soltanto una certa quantità di
  testo alla volta, misurata anch'essa in token: è la sua **finestra di
  contesto** (*context window*). Un documento che in inglese rientra nella
  finestra, in italiano può non rientrarci.
- In calcolo. Qui l'aumento non è proporzionale al numero di token, perché il
  costo dell'attenzione, che confronta ogni posizione con ogni altra, cresce con
  il quadrato della lunghezza: il 50 per cento di token in più moltiplica il
  lavoro dell'attenzione per $1{,}5^2 = 2{,}25$.

Questa disparità non deriva da una scelta contro l'italiano. Delle due cause,
la composizione del corpus si corregge addestrando il tokenizzatore su dati più
bilanciati; la morfologia, invece, appartiene alla lingua e non dipende dal
corpus.

Terzo: uno spazio in più o in meno cambia i token. Nei tokenizzatori moderni lo
spazio non fa da separatore invisibile, ma resta attaccato al token che lo
segue. Per questo `▁gatto` e `gatto` sono due voci diverse del vocabolario, con
due rappresentazioni diverse, imparate da occorrenze diverse. La prima voce è
molto comune, perché *gatto* è quasi sempre preceduto da uno spazio; la seconda,
per la stessa ragione, è rara.

Se ad esempio la richiesta termina con uno spazio, quello spazio fa già parte
dell'ingresso: il modello deve continuare con un token *senza* spazio iniziale,
cioè con la variante rara, su cui ha molta meno esperienza. Basta un solo
carattere invisibile in fondo alla richiesta perché la risposta possa
peggiorare, senza che se ne capisca il motivo. La fragilità non dipende dal
modello: gli hai dato in ingresso una sequenza diversa da quella che credevi.

Quarto: il vocabolario si fissa prima dell'addestramento, e dopo non si cambia
più. È la conseguenza più vincolante, perché riguarda la struttura interna del
modello. In ingresso c'è la *matrice di embedding*
$\mathbf{E} \in \mathbb{R}^{|V| \times d}$, con una riga per ogni token del
vocabolario: la riga contiene i $d$ numeri con cui quel token viene
rappresentato. In uscita c'è la proiezione finale
$\mathbf{W}_{\text{out}} \in \mathbb{R}^{d \times |V|}$, con una colonna per
ogni token, che assegna a ciascun token il punteggio con cui si decide quale
scrivere; nei modelli a pesi condivisi questa matrice coincide con
$\mathbf{E}^\top$.

Per aggiungere un token al vocabolario servono allora una riga e una colonna in
più, vuote, in due matrici che l'addestramento ha già riempito: i loro numeri
non sono mai stati regolati da nessun gradiente, mentre quelli intorno sono
stati regolati per mesi. Cambiare la segmentazione di un token esistente crea un
problema più grave, perché tutto ciò che il modello ha imparato su quella riga
si riferirebbe ormai a un'altra cosa.

[Il tokenizzatore è quindi parte del modello quanto i suoi pesi]{.pt-matita}, e
si distribuisce insieme a essi. Se il dominio d'uso non era rappresentato nel
corpus su cui il tokenizzatore è stato costruito (una lingua minore, la
notazione chimica, un linguaggio di programmazione poco diffuso), quel testo
resterà frammentato per tutta la vita del modello. Per rimediare bisogna
riaddestrare, o almeno estendere il vocabolario e adattare gli embedding dei
token nuovi. Sono operazioni costose, e per questo il tokenizzatore si sceglie
all'inizio, e con cura.

## Un'idea che vale oltre il testo

Un tokenizzatore costruisce un alfabeto discreto, cioè fatto di elementi
separati che si possono contare uno per uno, come le lettere e a differenza
delle sfumature di un colore. È un insieme finito di simboli con cui si può
scrivere qualunque testo in ingresso, e da cui si può ricomporre qualunque testo
in uscita.

Per un modello *autoregressivo*, che scrive un token alla volta guardando quelli
che ha già scritto, è l'insieme dei simboli fra cui sceglie, a ogni passo, il
successivo; per un encoder come BERT, che legge la frase intera, è l'alfabeto in
cui legge. Per il testo un alfabeto discreto esisteva già, quello dei caratteri,
e il lavoro è consistito nello scegliere i raggruppamenti giusti.

Altri segnali, invece, non hanno un alfabeto discreto. L'audio è un'onda
continua, e per darlo in ingresso a un modello autoregressivo bisogna prima
trasformarlo in una sequenza di simboli. Il metodo è la **quantizzazione
vettoriale** (*vector quantization*): si costruisce un catalogo (*codebook*) di
vettori campione, per esempio mille, si scorre la registrazione un breve tratto
alla volta, e a ogni tratto si assegna il numero del vettore del catalogo che
gli somiglia di più {cite}`oord2017neural`. L'onda diventa così una sequenza di
numeri fra uno e mille, cioè un testo scritto in un alfabeto di mille lettere.

Quando è una rete neurale a imparare il catalogo e il modo di riassumere ogni
tratto, il sistema prende il nome di *codec neurale*, a cui il capitolo
sull'audio dedica {doc}`una sezione </Audio/codec-neurali>`. Il problema è lo
stesso della tokenizzazione del testo, ma la soluzione è diversa, perché è
diversa la materia prima.

In entrambi i casi resta aperta una domanda: il testo e il suono devono davvero
passare per simboli scelti prima dell'addestramento? Per il testo esiste già una
strada che fa a meno del tokenizzatore. ByT5 legge e scrive direttamente i byte
con cui il testo è codificato (nella codifica standard, UTF-8)
{cite}`xue2022byt5`. Le sue sequenze sono in media circa quattro volte più
lunghe di quelle a sotto-parole, da due volte e mezzo più lunghe per il maltese
a nove volte per il khmer.

I modelli successivi riducono questo divario raggruppando i byte all'interno
della rete. MEGABYTE {cite}`yu2023megabyte` li raggruppa in blocchi di lunghezza
fissa; il Byte Latent Transformer {cite}`pagnoni2024byte` usa invece blocchi che
si allungano dove il byte successivo è facile da prevedere e si accorciano dove
è incerto, e misura questa incertezza con un piccolo modello addestrato a parte.
La suddivisione resta, ma non dipende più da un vocabolario fissato in anticipo:
nel primo caso la stabilisce una regola, nel secondo un modello. Gli autori
indicano come sviluppo futuro l'addestramento di quel modello insieme al resto
della rete.

In definitiva, se il tokenizzatore continua a essere usato, la ragione è
economica più che teorica: [i simboli accorciano le sequenze, ed è dalla
lunghezza delle sequenze che dipende il costo]{.pt-matita}.

`````{tab} Elementare
```{admonition} Da ricordare
:class: important
- Nell'addestramento WordPiece differisce da BPE per un solo aspetto, la scelta
  della coppia da unire. Nella versione che si insegna di solito non si sceglie
  la coppia più frequente, ma quella che compare insieme più spesso di quanto ci
  si aspetterebbe per caso («acqua minerale» contro «di un»); il criterio
  originale teneva conto anche di quante volte la fusione si applica.
- SentencePiece tratta il testo come una collana ininterrotta di simboli, in cui
  lo spazio è scritto come `▁`. Non serve dividere prima il testo in parole, e
  per questo SentencePiece è adatto anche al cinese e al giapponese, dove gli
  spazi non ci sono; dalla collana il testo si ricompone identico, a parte la
  pulizia fatta prima di infilarlo. Le perline si possono anche scegliere al
  contrario, partendo da una scatola troppo piena e togliendo quelle meno utili.
  Sotto i caratteri ci sono i byte, che sono sempre 256: partendo dai byte,
  nessun testo resta mai fuori.
- Le conseguenze sono concrete. I numeri vengono suddivisi secondo la frequenza
  e non secondo la posizione delle cifre, e l'aritmetica ne risente. L'italiano
  richiede più token dell'inglese, cioè più denaro e più spazio nella finestra
  di contesto. Uno spazio di troppo in fondo a una richiesta cambia la domanda.
  Il vocabolario, infine, una volta scelto non si cambia più, perché fa parte
  del modello quanto i numeri che il modello ha imparato.
```
`````

`````{tab} Superiore
```{admonition} Da ricordare
:class: important
- WordPiece {cite}`schuster2012japanese` ha la stessa struttura di BPE e sceglie
  la fusione che fa crescere di più la verosimiglianza. Il criterio con cui
  Google ha addestrato BERT non è pubblico, e la ricostruzione che circola
  sceglie la coppia che massimizza
  $\mathrm{freq}(ab)/(\mathrm{freq}(a)\,\mathrm{freq}(b))$, cioè quella che
  ricorre più spesso di quanto ci si aspetterebbe dal caso. I due criteri non
  coincidono: sul corpus dell'esempio il guadagno esatto sceglierebbe ancora
  `ss`.
- SentencePiece {cite}`kudo2018sentencepiece` tratta il testo come un flusso
  grezzo, con lo spazio marcato da `▁`. Non richiede una pre-segmentazione in
  parole, ed è applicabile anche al cinese e al giapponese, dove gli spazi fra
  le parole non esistono; la detokenizzazione restituisce esattamente il testo
  normalizzato. Il modello unigram, sua scelta predefinita, pota un vocabolario
  ampio con l'EM e permette di campionare le segmentazioni
  (*subword regularization*). A livello di carattere
  l'assenza di `<UNK>` dipende da quali caratteri comparivano nel corpus; a
  livello di byte diventa una proprietà garantita per costruzione, perché i byte
  sono 256.
- Le conseguenze si vedono a valle: i numeri sono segmentati in modo irregolare,
  e l'aritmetica diventa fragile; le lingue diverse dall'inglese consumano più
  token e più contesto; gli spazi cambiano la sequenza in ingresso; il
  vocabolario, fissato prima dell'addestramento, non si cambia più dopo, perché
  è parte del modello quanto i suoi pesi.
```
`````

Una volta fissati i token, e con un vettore per ogni documento, si può passare
dai dati ai modelli, a cominciare da {doc}`Insegnare a giudicare: classificare
il testo </NaturalLanguageProcessing/classificazione-testo>`.
