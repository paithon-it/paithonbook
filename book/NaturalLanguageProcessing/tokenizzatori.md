---
titolo_ricerca: "Byte Pair Encoding: come si tokenizza il testo"
descrizione: "Come si sceglie il vocabolario di un modello: il Byte Pair
  Encoding da compressore a tokenizzatore, un esempio svolto e il codice in
  Python."
---
# Come si spezza il testo: il Byte Pair Encoding

Nella {doc}`rappresentazione del testo
</NaturalLanguageProcessing/rappresentare-testo>` la suddivisione del testo in
token è stata presa come un dato di fatto. Del procedimento si è detto soltanto
l'essenziale: si parte dalle singole lettere e si uniscono, una dopo l'altra,
le coppie che compaiono più spesso. Resta da capire come si stabilisce quali
token debbano entrare nel vocabolario, e perché proprio quelli. Nessuno
potrebbe decidere manualmente come dividere ogni parola rara, ad esempio
*tokenizzazione*: lo stabilisce un algoritmo, che esamina un corpus enorme e
sceglie, uno alla volta, i token da inserire nel vocabolario.

Prima di descrivere l'algoritmo consideriamo le due scelte più semplici: un
vocabolario di parole intere e un vocabolario di singoli caratteri. Nessuna
delle due è praticabile, e per ragioni opposte. Con le parole intere il
vocabolario è enorme e non è mai completo; con i singoli caratteri è piccolo e
completo, ma rende molto più pesante il lavoro del modello.

Un vocabolario di parole intere non è mai completo perché, per quanto testo si
legga, continuano a comparire parole nuove. Il fenomeno è noto come **legge di
Heaps** (o di Herdan): il numero di parole diverse cresce insieme alla
lunghezza del testo, più lentamente di essa ma senza mai fermarsi. In formula,
un testo di $N$ parole ne contiene circa $kN^{\beta}$ diverse, dove $k$ e
$\beta$ sono due costanti e $0 < \beta < 1$. I valori misurati dell'esponente
vanno da circa $0{,}5$ nelle collezioni di documenti a $0{,}67$–$0{,}75$ nei
grandi corpora, a seconda del corpus e del genere
{cite}`herdan1960type,heaps1978information,jurafsky2026speech`. Ad esempio, se
un testo diventa quattro volte più lungo, le parole diverse che contiene
diventano fra due e tre volte tante.

Qualunque dimensione si scelga per il vocabolario, cinquantamila parole,
centomila, un milione, prima o poi si incontra una parola che non vi è
compresa: ad esempio un cognome (*Rossellini*), un refuso (*gattto*), un
termine tecnico (*ortogonalizzazione*) o un composto tedesco costruito sul
momento. Il sistema la sostituisce con un simbolo speciale, `<UNK>` (da
*unknown*, sconosciuto), e da quel momento quella parola per il modello non
esiste più: era il nome del paziente, il numero di serie, il soggetto della
frase, e al suo posto è rimasto un vuoto.

C'è poi un secondo problema, più grave. Oltre a leggere il testo, questi
modelli lo scrivono, e al simbolo `<UNK>` non corrisponde nessuna parola che si
possa scrivere. Qualora un modello lo producesse, nel testo resterebbe un
vuoto, e nessuno saprebbe come e con che cosa riempirlo.

La scelta opposta è un vocabolario composto dai singoli caratteri. In questo
caso le parole sconosciute non esistono più, perché qualunque parola, anche
mai vista, è fatta di caratteri che il vocabolario contiene.

Questa scelta comporta però due costi: il primo è la lunghezza delle sequenze.
Una parola italiana occupa in media cinque o sei caratteri, spazio compreso,
quindi un testo suddiviso in caratteri è circa cinque volte più lungo dello
stesso testo suddiviso in parole. La lunghezza incide soprattutto
sull’*attenzione*, il meccanismo con cui un modello moderno confronta ogni
posizione della sequenza con tutte le altre, descritto nella
{doc}`sezione sull'attenzione </Transformers/attenzione>`. Il numero di
confronti cresce con il quadrato della lunghezza: se le posizioni raddoppiano,
i confronti diventano quattro volte tanti. Per il testo suddiviso in
caratteri, che è circa cinque volte più lungo, il lavoro dell'attenzione è
quindi circa venticinque volte maggiore.

Il secondo costo riguarda la **capacità del modello**, cioè la quantità di
cose che il modello può imparare. Questa capacità è limitata, perché i
parametri in cui il modello conserva ciò che impara sono in numero finito. Un
modello che riceve il testo carattere per carattere deve usare una parte di
questa capacità soltanto per imparare che le lettere *g*, *a*, *t*, *t*, *o*
compaiono spesso in quest'ordine, cioè per ricostruire da solo le parole. Con
un vocabolario più grande non ne avrebbe bisogno, perché le parole più comuni
sarebbero già elementi del vocabolario.

La soluzione che si è affermata sta fra questi due estremi, e consiste nel
suddividere il testo in **sotto-parole** (*subword*). Le parole frequenti
restano intere, quelle rare vengono scomposte in parti più piccole già presenti
nel vocabolario, e nulla rimane fuori. Un algoritmo costruisce l'elenco delle
sotto-parole: il più usato è il *Byte Pair Encoding*.

## Il dilemma del vocabolario

La dimensione del vocabolario si sceglie tenendo conto di due costi che
variano in senso opposto: un vocabolario piccolo allunga le sequenze, un
vocabolario grande appesantisce il modello.

`````{tab} Elementare

La scatola di mattoncini della {doc}`rappresentazione del testo
</NaturalLanguageProcessing/rappresentare-testo>` si può riempire in due modi
estremi.

Nel primo la scatola contiene soltanto le ventuno lettere dell'alfabeto. Con le
lettere si può comporre qualunque parola, ma per ciascuna servono molti pezzi,
in media cinque o sei.

Nel secondo la scatola contiene un pezzo già pronto per ogni parola del
dizionario. Per comporre *casa* basta un pezzo solo. La scatola però diventa
enorme, e nonostante questo non è mai completa: se nel testo compare un
cognome come *Rossellini*, oppure una parola inventata, il pezzo corrispondente
nella scatola non c'è, e quella parola non si può comporre.

Una scatola enorme ha poi due svantaggi. Il primo è che chi costruisce deve
ricordare che cosa rappresenta ogni pezzo: se i pezzi diversi sono mille, le
cose da ricordare sono mille; se sono centomila, le cose da ricordare sono
centomila. Il secondo è che, ogni volta che deve scegliere il pezzo successivo,
chi costruisce deve passare in rassegna tutta la scatola: se i pezzi diversi
sono dieci volte di più, impiega dieci volte più tempo.

[La soluzione è una scatola mista]{.pt-matita}: contiene pezzi grandi per le
parole e le parti di parola che ricorrono spesso (*rosso*, *casa*, *-mente*,
*-zione*) e, come riserva per tutto il resto, le lettere singole. L'algoritmo
non decide quanti pezzi diversi può contenere la scatola: questo numero si
stabilisce prima di cominciare. Di solito è qualche decina di migliaia, e chi
deve lavorare in venti lingue sceglie un numero più alto, perché ogni lingua
aggiunge i suoi pezzi.

Resta da decidere quali pezzi grandi mettere nella scatola, dato che i posti
sono limitati. Gli algoritmi che seguono rispondono tutti allo stesso modo,
almeno in linea di principio: scelgono i pezzi che riducono di più il numero
di pezzi necessari a comporre il testo, cioè quelli che ricorrono spesso. Ogni
volta che uno di questi pezzi compare, infatti, ne basta uno solo dove
altrimenti servirebbero più lettere: più un pezzo è frequente, più pezzi fa
risparmiare.

`````

`````{tab} Superiore

Sia $V$ il vocabolario e $|V|$ la sua cardinalità. Consideriamo due quantità
che dipendono da $|V|$ in modo opposto: al crescere del vocabolario la prima
diminuisce e la seconda aumenta.

La prima è la lunghezza media della sequenza dopo la tokenizzazione. Si misura
con la **fertilità** (*fertility*) del tokenizzatore {cite}`rust2021good`, cioè
con il numero medio di token prodotti per ogni parola del testo. La fertilità
cresce al diminuire di $|V|$, e nei due casi estremi assume questi valori: se
i token sono i singoli caratteri è pari alla lunghezza media di una parola in
lettere; se i token sono le parole intere vale $1$. La lunghezza $n$ della
sequenza è la grandezza che governa il costo dell'attenzione,
$O(n^2 d_{\text{model}})$, e il consumo della finestra di contesto.

La seconda è il numero di parametri legati al vocabolario. La matrice di
embedding ha forma $|V| \times d_{\text{model}}$, e la matrice di proiezione
finale ha la stessa forma, se non è condivisa con la prima. Ad esempio, con
$|V| = 50\,000$ e
$d_{\text{model}} = 4096$ la sola matrice di embedding contiene $204{,}8$
milioni di parametri: circa otto volte i parametri di una ResNet-50 intera
(attorno ai 25 milioni), usati soltanto per assegnare un vettore a ciascun
token. Inoltre la softmax finale opera su $|V|$ classi, e il suo costo cresce
linearmente con la cardinalità del vocabolario.

I vocabolari usati in pratica contengono da qualche decina di migliaia a
qualche centinaio di migliaia di token. [In questo intervallo nessuno dei due
costi prevale sull'altro]{.pt-matita}, e i valori più alti si scelgono quando
il modello deve coprire molte lingue. Il valore di $|V|$ non è determinato
dagli algoritmi che seguono: è un iperparametro, fissato prima
dell'addestramento. Ciascun algoritmo stabilisce soltanto quali token inserire
nel vocabolario, secondo un proprio criterio, fino a raggiungere la
cardinalità richiesta.

`````

## Byte Pair Encoding: da compressore a tokenizzatore

Il più usato fra gli algoritmi che costruiscono un vocabolario di sotto-parole
non nasce nella linguistica computazionale ma nella compressione dei file, e
lavora sui byte. Un byte è un gruppo di otto bit, cioè di otto
caselle che valgono 0 o 1, e può quindi assumere $2^8 = 256$ valori. Un file di
testo è una sequenza di byte, ma di quei 256 valori ne usa solo una parte,
quelli che corrispondono alle lettere, alle cifre e alla punteggiatura che
contiene. Tutti gli altri restano inutilizzati, e sono proprio questi byte
liberi che l'algoritmo di compressione originale sfrutta.

Nel febbraio 1994 Philip Gage pubblica sul *C Users Journal* un algoritmo
molto semplice {cite}`gage1994new`: trova la coppia di byte adiacenti più
frequente nel file, la sostituisce ovunque con uno dei byte liberi, annota la
sostituzione in una tabella e ripete l'operazione. Alla fine il file è più
corto (dove c'erano due byte adesso ce n'è uno) e la tabella dice come
ricostruirlo. Il nome che Gage gli dà è **byte pair encoding**, BPE.

Una ventina d'anni dopo, nel 2015, Rico Sennrich, Barry Haddow e Alexandra
Birch {cite}`sennrich2016neural` si accorgono che quell'algoritmo di
compressione risolve un problema completamente diverso, quello delle parole
rare nella traduzione automatica. Rispetto all'originale cambiano due cose:
fondono caratteri (e sequenze di caratteri) anziché byte, e lo scopo non è più
comprimere il file, per cui si fermano quando il vocabolario ha raggiunto la
dimensione voluta. Nel loro articolo scrivono testualmente che il numero di
fusioni è l'unico iperparametro dell'algoritmo: tutte le altre scelte sono
determinate dai conteggi. Il lavoro esce nel 2016, e la
famiglia di algoritmi che ne discende, BPE su caratteri o su byte, è oggi alla
base dei tokenizzatori della maggior parte dei grandi modelli che generano
testo.

```{figure} ../figures/tokenizzazione-bpe.svg
:name: fig-tokenizzazione-bpe
:alt: "Catena in tre stadi. La parola «straordinariamente», che nel vocabolario del tokenizzatore di GPT-2 non esiste per intero, viene spezzata in cinque sottoparole, stra, ord, inar, iam ed ente; ciascuna sottoparola viene poi convertita nel proprio identificativo numerico, 3534, 585, 22050, 1789 e 21872, e il modello riceve i cinque numeri."
:width: 92%

Cosa arriva al modello, nel tokenizzatore di GPT-2 (la parola è presa
dentro una frase, con lo spazio che la precede). Una parola lunga e rara non
entra nel vocabolario intera: viene composta con sotto-parole che il
vocabolario contiene, e ogni sotto-parola diventa un numero.
```

La catena della {numref}`fig-tokenizzazione-bpe` chiarisce un equivoco diffuso:
il modello non riceve né parole né caratteri, ma numeri. Sono gli
**identificativi** (ID) dei token, cioè la posizione che ciascun token occupa
nell'elenco del vocabolario. L'identificativo è un'etichetta e non una
quantità: trattarlo come una quantità era il difetto della numerazione
progressiva, incontrato nella rappresentazione del testo. Il modello lo usa
soltanto per individuare una riga in una tabella, la *matrice di embedding*, e
in quella riga trova i numeri con cui rappresenta il token.

Il confine fra un token e il successivo, inoltre, dipende dalle frequenze e
non dalla grammatica. Ecco come il tokenizzatore di GPT-2 suddivide alcune
parole:

```python
from transformers import AutoTokenizer

gpt2 = AutoTokenizer.from_pretrained("gpt2")       # il tokenizzatore di GPT-2

# dentro una frase ogni parola arriva con lo spazio che la precede
for parola in [" straordinariamente", " tokenizzazione", " ortogonalizzazione",
               " the", " casa"]:
    ids = gpt2.encode(parola)
    pezzi = [gpt2.decode([i]) for i in ids]
    print(f"{parola.strip()}: {len(ids)} token {pezzi}")
    print(f"    ID {ids}")
```

```text
straordinariamente: 5 token [' stra', 'ord', 'inar', 'iam', 'ente']
    ID [3534, 585, 22050, 1789, 21872]
tokenizzazione: 4 token [' token', 'izz', 'az', 'ione']
    ID [11241, 6457, 1031, 7935]
ortogonalizzazione: 7 token [' or', 't', 'og', 'onal', 'izz', 'az', 'ione']
    ID [393, 83, 519, 20996, 6457, 1031, 7935]
the: 1 token [' the']
    ID [262]
casa: 2 token [' cas', 'a']
    ID [6124, 64]
```

Le parole lunghe e rare vengono suddivise in token che compaiono anche in altre
parole. Ad esempio, *tokenizzazione* e *ortogonalizzazione* terminano con gli
stessi tre token, `izz`, `az` e `ione`, che hanno gli stessi ID. Si vede anche
che lo spazio che precede la parola resta unito al suo primo token. La parola
inglese *the* è un token solo, perché è frequentissima nei testi su cui questo
tokenizzatore è stato costruito, quasi tutti in inglese; la parola *casa*, che
in quei testi è rara, viene divisa in due. La frequenza che conta, dunque, è
quella nel corpus con cui il tokenizzatore è stato costruito, e non quella
nella lingua di chi lo usa.

`````{tab} Elementare

Il procedimento ha quattro passi.

1. Spezza tutte le parole del corpus nelle loro lettere. Il vocabolario di
   partenza è fatto soltanto di lettere.
2. Esamina tutto il corpus e conta quante volte compare ogni coppia di simboli
   vicini. In un testo italiano reale le coppie più frequenti sono
   combinazioni banali, come `re` o `to`.
3. Unisci i due simboli della coppia più frequente in un simbolo nuovo, ovunque
   compaiono: da questo momento il simbolo nuovo conta come un pezzo solo.
   Questa operazione si chiama **fusione**, e va annotata in un elenco.
4. Ricomincia a contare, e ripeti finché il vocabolario non ha raggiunto la
   dimensione decisa in partenza. Il numero di fusioni necessarie è pari al
   numero di pezzi che la scatola deve contenere, meno il numero di lettere da
   cui si è partiti: per una scatola da 30.000 pezzi, partendo da 100 lettere,
   servono 29.900 fusioni.

A ogni passo l'algoritmo sceglie la coppia che in quel momento è la più
frequente, senza considerare i passi successivi. Per questo la scatola che
ottiene alla fine non è necessariamente la migliore possibile. È stato però
dimostrato che il risultato ottenuto vale sempre almeno una certa frazione di
quello migliore.

La parte lenta è il conteggio, perché a ogni passo bisogna rileggere tutto il
testo da capo, e i passi sono migliaia. Per risparmiare tempo si può tenere un
registro dei punti del testo in cui compare ogni coppia: dopo una fusione basta
aggiornare i conteggi nei punti in cui compariva la coppia appena fusa, senza
rileggere tutto il testo.

Alla fine hai due cose: un elenco di pezzi (il vocabolario) e, soprattutto,
l’**elenco ordinato delle fusioni**. Il secondo è più importante del primo,
perché funziona come una ricetta: dice quali fusioni eseguire, e in quale
ordine. Per tokenizzare una parola nuova non serve cercarla da nessuna parte:
[la si spezza in lettere e le si applicano le stesse fusioni, nello stesso
ordine in cui erano state imparate]{.pt-matita}. Se la parola contiene pezzi
già noti, questi si ricompongono; se non ne contiene nessuno, resta una fila di
lettere.

Applicare l'elenco intero a ogni parola sarebbe però uno spreco, perché in un
testo le stesse poche parole si ripetono di continuo. Per questo, la prima
volta che si incontra una parola si annota il risultato accanto ad essa; dalla
seconda volta in poi basta rileggerlo.

`````

`````{tab} Superiore

Sia $C$ il corpus, rappresentato come l'insieme delle sue parole distinte,
ciascuna con la propria frequenza, e sia $\Sigma$ l'alfabeto dei caratteri che
vi compaiono. Ogni parola è inizialmente una sequenza di simboli in $\Sigma$.
A ogni passo si sceglie

$$
(a^\star, b^\star) \;=\; \arg\max_{(a,b)} \ \mathrm{freq}(ab),
$$

dove $\mathrm{freq}(ab)$ è il numero di occorrenze della coppia adiacente
$(a,b)$ nell'intero corpus, ciascuna pesata per la frequenza della parola che
la contiene. Ogni occorrenza di $(a^\star,b^\star)$ viene quindi sostituita
con il simbolo concatenato $a^\star b^\star$, che entra a far parte del
vocabolario, e la coppia viene aggiunta in coda alla **lista delle fusioni**
$M = (m_1, \dots, m_k)$. Il processo si arresta quando $|\Sigma| + k$
raggiunge la cardinalità $|V|$ desiderata, e il numero di fusioni è quindi
$k = |V| - |\Sigma|$. Il modello finale è la coppia $(\Sigma, M)$.

Per codificare una stringa mai vista la si scompone nei suoi caratteri e le si
applicano le fusioni $m_1, \dots, m_k$, una dopo l'altra, nell'ordine in cui
compaiono nella lista. L'ordine è essenziale: una fusione può agire su simboli
che vengono prodotti soltanto da fusioni precedenti e, di conseguenza,
scambiando due fusioni si ottiene in generale una segmentazione diversa. La
procedura è deterministica e non comporta alcuna ricerca: [BPE non cerca la
segmentazione ottima di una parola, ma restituisce quella che si ottiene
applicando le fusioni nell'ordine in cui sono state imparate]{.pt-matita}.
Questa caratteristica spiega alcuni risultati che a prima vista sorprendono.

Quanto alla complessità, contare le coppie da zero a ogni passo richiede
$O(N)$, con $N$ lunghezza totale del corpus in simboli, per un totale di
$O(Nk)$. Le implementazioni efficienti evitano questo ricalcolo: mantengono un
indice dalla coppia alle posizioni in cui compare e aggiornano solo i conteggi
toccati dalla fusione, con una coda di priorità sulle frequenze.
L'addestramento resta comunque un'operazione da fare una volta sola. Per la
codifica, applicare tutte le fusioni a una parola di $L$ caratteri, una dopo
l'altra e senza accorgimenti, richiede $O(kL)$. In pratica si usa una cache
parola $\to$ token, che conserva la segmentazione delle parole già
incontrate: poiché la distribuzione delle parole è fortemente sbilanciata, e
poche parole coprono gran parte di un testo, il costo ammortizzato si riduce
drasticamente.

Come la codifica, anche l'addestramento è greedy: a ogni passo sceglie la
fusione localmente migliore. La funzione obiettivo che questa scelta
approssima è stata formalizzata solo di recente, perché né Gage né Sennrich e
colleghi la enunciano. Zouhar e colleghi {cite}`zouhar2023formal` descrivono
BPE come la massimizzazione di un'utilità di compressione, cioè di quanto il
corpus si accorcia con $k$ fusioni. Dimostrano poi che la scelta greedy
raggiunge almeno una frazione $\frac{1}{\sigma}\bigl(1 - e^{-\sigma}\bigr)$
del valore ottimo, dove $\sigma$ è la curvatura totale all'indietro
dell'utilità rispetto alla sequenza di fusioni ottima. Stimando $\sigma$ sui
dati, la garanzia vale circa $0{,}37$ su stringhe piccole e sintetiche e
$0{,}43$ su testo inglese. Lo stesso lavoro mostra inoltre che, con l'indice e
la coda di priorità, il costo dell'addestramento scende da $O(Nk)$ a
$O(N \log k)$.

`````

Descritto in questo modo, BPE lavora su una parola per volta, e nei token non
resta alcuna traccia della posizione che occupavano nella parola. Ne derivano
due problemi. Il primo è che il token `to` ricavato dalla fine di `bassotto` e
il token `to` con cui comincia una parola come `tornare` sono, per il modello,
la stessa voce del vocabolario, anche se il primo chiude una parola e il
secondo apre un verbo. Il secondo è che, quando si ricompone il testo a
partire dai token, non c'è modo di sapere dove finisce una parola e dove
comincia la successiva.

Le implementazioni reali aggiungono perciò un **marcatore**. Nel lavoro
originale è un simbolo di fine parola, `</w>`. In altri tokenizzatori è un
simbolo di inizio parola, unito allo spazio che la precede: è la soluzione di
SentencePiece, descritto in {doc}`Oltre il BPE
</NaturalLanguageProcessing/oltre-il-bpe>`. Nell'esempio svolto il marcatore
è omesso per non appesantire i calcoli.

## L'esempio svolto: cinque parole, quattro fusioni

Per seguire il procedimento passo per passo svolgiamo i calcoli a mano, su un
corpus giocattolo di cinque parole italiane, ciascuna con la sua frequenza. Le
parole sono state scelte perché si somigliano, e quindi hanno
alcune parti in comune:

| parola | frequenza |
|---|---|
| `basso` | 6 |
| `bassotto` | 2 |
| `bosso` | 3 |
| `rosso` | 9 |
| `rossetto` | 5 |

In tutto sono $6 \cdot 5 + 2 \cdot 8 + 3 \cdot 5 + 9 \cdot 5 + 5 \cdot 8 = 146$
caratteri (il totale tornerà utile con WordPiece, un criterio alternativo che
divide per le frequenze dei singoli caratteri). All'inizio ogni parola è
divisa nelle sue lettere: `b a s s o`, `b a s s o t t o`, e così via.

**Passo 1.** Contiamo quante volte compare ogni coppia di lettere adiacenti.
Ogni parola contribuisce al conteggio tante volte quante compare nel corpus.
Ad esempio `basso`, che compare 6 volte, contiene le coppie `b`+`a`, `a`+`s`,
`s`+`s` e `s`+`o`, e aggiunge quindi 6 al conteggio di ciascuna di esse.

Sommando i contributi di tutte le parole si ottiene il conteggio di ogni
coppia. La coppia `s`+`s` compare una volta in ciascuna delle cinque parole,
quindi il suo conteggio è la somma delle cinque frequenze:
$6+2+3+9+5 = 25$. La coppia `s`+`o` compare in tutte le parole tranne
`rossetto`, dove dopo la doppia s c'è una e, e il suo conteggio è
$6+2+3+9 = 20$. La coppia `r`+`o` compare solo in `rosso` e `rossetto`, e il
suo conteggio è $9+5 = 14$. L'elenco completo è il seguente:

| coppia | conteggio | dove compare |
|---|---|---|
| `s` `s` | **25** | in tutte e cinque le parole |
| `s` `o` | 20 | tutte tranne `rossetto` |
| `o` `s` | 17 | `bosso`, `rosso`, `rossetto` |
| `r` `o` | 14 | `rosso`, `rossetto` |
| `b` `a` | 8 | `basso`, `bassotto` |
| `a` `s` | 8 | `basso`, `bassotto` |
| `t` `t` | 7 | `bassotto`, `rossetto` |
| `t` `o` | 7 | `bassotto`, `rossetto` |
| `s` `e` | 5 | `rossetto` |
| `e` `t` | 5 | `rossetto` |
| `b` `o` | 3 | `bosso` |
| `o` `t` | 2 | `bassotto` |

La coppia più frequente è `s`+`s`, con 25 occorrenze, e la prima fusione
produce il simbolo `ss`. Dopo la fusione il corpus diventa
`b a ss o`, `b a ss o t t o`, `b o ss o`, `r o ss o`, `r o ss e t t o`.

**Passo 2.** Le coppie si contano di nuovo, perché dopo la fusione alcune sono
cambiate. Il simbolo `ss` vale ora come una lettera sola, e forma coppie con i
simboli che gli stanno accanto. La coppia `ss`+`o` compare in `basso`,
`bassotto`, `bosso` e `rosso`, e il suo conteggio è $6+2+3+9 = 20$. La coppia
`o`+`ss` compare in `bosso`, `rosso` e `rossetto`, e il suo conteggio è
$3+9+5 = 17$. I conteggi delle altre coppie hanno gli stessi valori di prima:
`r o` resta 14, `b a` e `a ss` valgono 8, `t t` e `t o` valgono 7. La coppia
più frequente è quindi `ss`+`o`, con 20 occorrenze, e la seconda fusione
produce il simbolo `sso`.

**Passo 3.** Quattro parole su cinque contengono ora il simbolo `sso`:
`b a sso`, `b a sso t t o`, `b o sso` e `r o sso`. La parola `rossetto` è
rimasta invece `r o ss e t t o`, perché in essa la doppia s non è seguita da
una o. I nuovi conteggi sono questi: `r`+`o` vale 14 (compare in `rosso` e
`rossetto`), `o`+`sso` vale $3+9 = 12$, mentre `b`+`a` e `a`+`sso` valgono 8
ciascuna. La coppia più frequente è `r`+`o`, con 14 occorrenze, e la terza
fusione produce il simbolo `ro`.

**Passo 4.** La coppia più frequente è `ro`+`sso`, con 9 occorrenze, che sono
esattamente quelle della parola `rosso`. La fusione produce `rosso`: una
parola intera è diventata un singolo token.

La regola applicata è sempre la stessa. I simboli `ss`, `sso` e `ro` si sono
formati per primi perché sono condivisi da più parole, e *rosso*, che è la
parola più frequente del corpus, è la prima a diventare un token unico. Per la
stessa ragione, nei tokenizzatori reali, [le parole più frequenti nel corpus
di addestramento formano un token solo, mentre quelle rare ne richiedono
parecchi]{.pt-matita}: nel vocabolario di GPT-2, ad esempio, *the* è un token
unico e *ortogonalizzazione* ne richiede sette.

La {numref}`fig-bpe-fusioni` mostra i quattro passi. A sinistra ci sono le
cinque parole, con un simbolo per scatola, e a ogni fusione le scatole della
coppia scelta si saldano in una sola. A destra c'è l'elenco delle fusioni, che
a ogni passo si allunga di una riga, con il conteggio della coppia scelta.

```{figure} ../figures/bpe-fusioni.svg
:name: fig-bpe-fusioni
:alt: Cinque parole di un corpus giocattolo, spezzate in caratteri. A ogni passo la coppia adiacente più frequente diventa un simbolo solo: le scatole si saldano, l'elenco delle fusioni si allunga con il conteggio che ha fatto vincere quella coppia (ss 25, sso 20, ro 14, rosso 9) e il corpus si accorcia da 146 pezzi a 121, 101, 87 e infine 78, finché la parola «rosso» sta in un token solo.
:width: 96%

Le quattro fusioni, una dopo l'altra. A ogni passo la coppia più frequente
diventa un pezzo solo e il corpus si accorcia: 146 pezzi, poi 121, 101, 87 e
infine 78, con `rosso` in una scatola sola.
```

Dopo quattro fusioni il vocabolario contiene le sette lettere del corpus (`a b
e o r s t`) e i quattro simboli nuovi: `ss`, `sso`, `ro` e `rosso`. Al passo
successivo due coppie avrebbero lo stesso conteggio, perché `b`+`a` e `a`+`sso`
valgono entrambe 8. Serve quindi una regola per scegliere, e l'implementazione
in Python dell'algoritmo la fissa in modo esplicito: a parità di conteggio si
sceglie la coppia che viene prima in ordine alfabetico. La regola è necessaria
perché un tokenizzatore, eseguito di nuovo sullo stesso corpus, deve produrre
lo stesso vocabolario: in caso contrario tutto ciò che il modello ha imparato
farebbe riferimento ai token sbagliati.

### La parola mai vista

Per mettere alla prova il vocabolario tokenizziamo una parola che nel corpus
non c'era, ad esempio `bassetto`. Si parte dalle sue lettere,
`b a s s e t t o`, e si applicano le fusioni nell'ordine in cui sono state
imparate. Delle prime quattro se ne applica una sola, `ss`, che trasforma la
parola in `b a ss e t t o`. La fusione `sso` non si applica, perché dopo la
doppia s c'è una e; le fusioni `ro` e `rosso` non si applicano, perché la
parola non contiene i simboli che dovrebbero unire.

Quattro fusioni producono però un vocabolario troppo piccolo, e per questo
proseguiamo fino a dieci. Le sei fusioni che si aggiungono sono, nell'ordine e
con il conteggio della coppia scelta, `a`+`sso` → `asso` (8),
`b`+`asso` → `basso` (8), `t`+`o` → `to` (7), `t`+`to` → `tto` (7), `e`+`tto` →
`etto` (5) e `ro`+`ss` → `ross` (5). Con le dieci fusioni, `bassetto` viene
segmentata così:

```
b | a | ss | etto
```

I token sono quattro, non compare nessun `<UNK>`, e due dei quattro (`ss` ed
`etto`) sono simboli imparati con le fusioni. C'è però un risultato che a
prima vista sorprende: il vocabolario contiene il token `basso`, prodotto
dalla sesta fusione, eppure in `bassetto` le lettere `b` e `a` restano due
token separati. Il motivo è che `b` e `a` possono finire nello stesso token in
un solo modo, cioè con due fusioni in successione: prima `a`+`sso`, poi
`b`+`asso`. In
`bassetto` la prima delle due non si può applicare, perché dopo la doppia s
c'è una *e* e il simbolo `sso` non si forma; di conseguenza non si applica
nemmeno la seconda. La coppia `b`+`a`, per quanto frequente nel corpus, non è
mai stata registrata come fusione autonoma.

BPE, quindi, non cerca la scomposizione migliore di una parola: applica le
fusioni nell'ordine in cui le ha imparate. La segmentazione che
ottiene somiglia spesso a quella morfologica, ma non coincide con essa, e
quando le due sono diverse prevale l'ordine delle fusioni.

Un caso più estremo è quello di un cognome mai visto, come `rossellini`, che
viene diviso in sette token:

```
ross | e | l | l | i | n | i
```

Questo è il costo delle sotto-parole: ciò che è raro richiede molti token. Lo
stesso costo ricompare in due casi, discussi in {doc}`Oltre il
BPE </NaturalLanguageProcessing/oltre-il-bpe>`: nei numeri, che vengono divisi
in modo irregolare, e nelle lingue diverse dall'inglese, che vengono
frammentate di più.

Lo stesso cognome mostra anche a quale condizione vale la promessa secondo cui
«nulla rimane fuori». La `l`, la `i` e la `n` di `rossellini` non compaiono mai
nel nostro corpus giocattolo, che è composto da cinque parole e contiene in
tutto sette lettere: `a b e o r s t`. Un tokenizzatore reale, prima di
restituire un token, controlla che sia presente nel vocabolario. Poiché quelle
tre lettere nel vocabolario non ci sono, al loro posto restituirebbe cinque
`<UNK>`, uno per ogni occorrenza: su sette token, cinque sarebbero simboli di
parola sconosciuta. Il codice didattico del BPE in Python non esegue questo
controllo, e restituisce i simboli rimasti così come sono: serve a illustrare
l'algoritmo, e non a tokenizzare testi reali.

[L'affermazione «con le sotto-parole nulla rimane fuori» vale quindi a una
condizione: che l'alfabeto di partenza contenga tutti i caratteri che il
tokenizzatore incontrerà]{.pt-matita}. Non è una proprietà garantita
dall'algoritmo, perché dipende dal corpus di addestramento. Con il corpus
giocattolo la condizione non è soddisfatta, come mostra `rossellini`. Con un
corpus reale lo è quasi sempre, ma basta un ideogramma raro, o un'emoji
introdotta di recente, perché venga meno. I tokenizzatori basati sui byte
superano questo limite, perché il loro alfabeto di partenza comprende tutti i
valori possibili di un byte.

## Il BPE in Python

L'algoritmo è abbastanza breve da stare in una pagina, senza librerie
esterne. Il programma conta le coppie, fonde la più frequente e ripete
l'operazione; poi applica le fusioni imparate a una parola nuova.

```python
from collections import Counter

# corpus giocattolo: parola -> quante volte compare
corpus = {"basso": 6, "bassotto": 2, "bosso": 3, "rosso": 9, "rossetto": 5}


def conta_coppie(pezzi, corpus):
    """Frequenza di ogni coppia adiacente, pesata sulle occorrenze della parola."""
    coppie = Counter()
    for parola, simboli in pezzi.items():
        for coppia in zip(simboli, simboli[1:]):
            coppie[coppia] += corpus[parola]
    return coppie


def fondi(simboli, coppia):
    """Sostituisce ogni occorrenza della coppia con il simbolo unito."""
    uniti, i = [], 0
    while i < len(simboli):
        if i < len(simboli) - 1 and (simboli[i], simboli[i + 1]) == coppia:
            uniti.append(simboli[i] + simboli[i + 1])
            i += 2
        else:
            uniti.append(simboli[i])
            i += 1
    return tuple(uniti)


def addestra(corpus, n_fusioni):
    pezzi = {parola: tuple(parola) for parola in corpus}   # si parte dai caratteri
    fusioni, conteggi = [], []
    for _ in range(n_fusioni):
        coppie = conta_coppie(pezzi, corpus)
        if not coppie:
            break
        # la più frequente; a parità di conteggio, la prima in ordine alfabetico
        coppia = min(coppie, key=lambda c: (-coppie[c], c))
        fusioni.append(coppia)
        conteggi.append(coppie[coppia])
        pezzi = {p: fondi(s, coppia) for p, s in pezzi.items()}
    return fusioni, conteggi


def tokenizza(parola, fusioni):
    """Riapplica le fusioni imparate, nello stesso ordine."""
    simboli = tuple(parola)
    for coppia in fusioni:
        simboli = fondi(simboli, coppia)
    return simboli


iniziali = {parola: tuple(parola) for parola in corpus}
print("coppie al primo passo:", conta_coppie(iniziali, corpus).most_common(5))

fusioni, conteggi = addestra(corpus, 10)
for i, ((a, b), n) in enumerate(zip(fusioni, conteggi), 1):
    print(f"{i:2d}. {a} + {b} -> {a + b}  ({n})")

print("bassetto   ->", tokenizza("bassetto", fusioni))
print("rossellini ->", tokenizza("rossellini", fusioni))
```

```text
coppie al primo passo: [(('s', 's'), 25), (('s', 'o'), 20), (('o', 's'), 17), (('r', 'o'), 14), (('b', 'a'), 8)]
 1. s + s -> ss  (25)
 2. ss + o -> sso  (20)
 3. r + o -> ro  (14)
 4. ro + sso -> rosso  (9)
 5. a + sso -> asso  (8)
 6. b + asso -> basso  (8)
 7. t + o -> to  (7)
 8. t + to -> tto  (7)
 9. e + tto -> etto  (5)
10. ro + ss -> ross  (5)
bassetto   -> ('b', 'a', 'ss', 'etto')
rossellini -> ('ross', 'e', 'l', 'l', 'i', 'n', 'i')
```

Le prime quattro fusioni coincidono con quelle calcolate a mano, e hanno gli
stessi conteggi (25, 20, 14 e 9). Con frequenze diverse cambierebbero sia le
fusioni sia il loro ordine: un tokenizzatore conosce delle parole soltanto
ciò che ha contato nel corpus di addestramento, e ogni modello che lo usa
eredita queste scelte.

`````{tab} Elementare
```{admonition} Da ricordare
:class: important
- Nella scatola dei mattoncini, con le sole lettere si può comporre qualunque
  parola, ma servono moltissimi pezzi; con un pezzo già pronto per ogni parola
  del dizionario ne basta uno per parola, ma la scatola diventa enorme e non è
  mai completa. La soluzione che si è affermata è una scatola mista: pezzi
  grandi per ciò che ricorre spesso e lettere singole di riserva per tutto il
  resto. Funziona a condizione che il testo di partenza contenga tutte le
  lettere che si potranno incontrare.
- BPE parte dalle lettere e unisce ogni volta la coppia di pezzi vicini
  che compare più spesso, annotando la fusione in un elenco. Per dividere una
  parola mai vista non ha bisogno di cercarla da nessuna parte: le applica le
  fusioni dell'elenco, nello stesso ordine. Non cerca la scomposizione
  migliore: esegue sempre la stessa ricetta.
- Al modello arrivano dei numeri, gli ID dei pezzi, che servono soltanto a
  trovare la riga giusta in una tabella. Quali parole restino intere dipende
  dal testo su cui il tokenizzatore è stato costruito: in GPT-2 *the* è un
  pezzo solo, mentre *casa* è divisa in due.
```
`````

`````{tab} Superiore
```{admonition} Da ricordare
:class: important
- Un vocabolario di parole intere produce `<UNK>` (informazione persa, che il
  modello non può generare) e, per la legge di Heaps, non è mai completo. Un
  vocabolario di caratteri allunga le sequenze, e con esse il costo quadratico
  dell'attenzione. Le sotto-parole sono la soluzione intermedia, e la
  copertura è garantita solo per i caratteri visti in addestramento.
- BPE {cite}`sennrich2016neural` parte dai caratteri e fonde, una alla volta,
  la coppia adiacente più frequente. Il modello è la lista ordinata delle
  fusioni, e tokenizzare una parola nuova è riapplicarle nello stesso ordine,
  senza cercare la segmentazione migliore. Anche la scelta delle fusioni è
  greedy, con una garanzia di approssimazione su un'utilità di compressione
  {cite}`zouhar2023formal`.
- Il modello riceve gli ID dei token, che indicizzano le righe della matrice
  di embedding: il loro valore numerico non porta alcuna informazione.
```
`````

Il procedimento descritto si può modificare in tre punti: il criterio con cui
si sceglie la coppia da fondere (WordPiece); il modo in cui si tratta il testo
grezzo, spazi compresi, prima del conteggio (SentencePiece, che al posto delle
fusioni può usare anche un modello diverso); e l'alfabeto di partenza, che con
i 256 valori di un byte diventa completo una volta per tutte. Sono gli
argomenti di {doc}`Oltre il BPE
</NaturalLanguageProcessing/oltre-il-bpe>`, e le loro conseguenze arrivano fino
al costo di ogni richiesta inviata a un modello.
