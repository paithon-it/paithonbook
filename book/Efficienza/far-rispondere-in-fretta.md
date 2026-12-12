---
titolo_ricerca: "Inferenza veloce: come far rispondere in fretta un modello"
descrizione: "Perché far rispondere un modello è un problema di traffico di dati
  più che di calcolo, e le tre strade per renderlo veloce una volta che ci sta
  in memoria."
---
# Starci non è rispondere: la mappa dell’altra metà

Le tre leve del capitolo rendono il modello più piccolo, e un modello più
piccolo entra nella memoria della macchina. «Ci sta in memoria?» e «risponde
in fretta?» sono però due domande diverse: le tre leve rispondono alla prima,
mentre la seconda non si risolve del tutto rimpicciolendo il modello.

Tre risposte importanti alla seconda domanda non modificano il modello, e per
questo si trovano nella {doc}`sezione sui grandi modelli linguistici
</Transformers/llm>` e in quella su {doc}`LLMOps </MLOps/llmops>`, dedicata a
come si mettono in servizio quei modelli. Prima di descriverle, vediamo perché
le due domande sono diverse.

## Perché rispondere è un problema di traffico

La ragione si ricava da un calcolo che non richiede misure e non dipende da
nessuna macchina: basta contare le operazioni da eseguire e i byte da leggere.

`````{tab} Elementare

Hai la cantina piena di casse e la cucina al piano di sopra. Per apparecchiare
devi scendere in cantina, prendere una cassa e risalire. La cassa pesa sempre
lo stesso e le scale sono sempre quelle, quindi il viaggio richiede la stessa
fatica sia che tu serva una persona sia che ne serva venti.

Se apparecchi per venti persone, scendi una volta e quella fatica si divide su
venti coperti. Se apparecchi per una persona sola, scendi una volta lo stesso,
e tutta la fatica del viaggio ricade su quell’unico coperto. Se poi devi
scendere una volta per ogni coperto, passi la giornata sulle scale e in cucina
non fai niente.

Per capire se a rallentare il lavoro sono le scale o la cucina basta
confrontare due numeri. Il primo è quanti coperti riesci ad apparecchiare nel
tempo di un viaggio in cantina; il secondo è quanti coperti servi con il
carico che porti su in un viaggio.

Supponi, ad esempio, di riuscire ad apparecchiare cento coperti nel tempo di un
viaggio. Se il carico che porti su basta per un coperto solo, a decidere quanto
tempo ci vuole sono le scale, e le mani aspettano. Se invece il carico basta
per duecento coperti, mentre apparecchi hai tutto il tempo di fare il viaggio
successivo, e a decidere sono le mani. Il confine fra i due casi dipende
dalla casa: con scale più corte, o con mani più lente, si sposta.

In un computer succede esattamente questo. I pesi del modello stanno «in
cantina», cioè nella memoria, e per usarli in un calcolo qualunque bisogna
portarli su, fino al processore: la cucina, dove si fanno i calcoli. I coperti
sono gli elementi che il modello elabora insieme con gli stessi pesi. I pesi
sono tanti (in un modello vero occupano gigabyte), e il viaggio è lo stesso sia
che servano a un elemento solo sia che servano a duecento elementi insieme.

Le casse, però, non devono per forza pesare così tanto. Scrivere ogni peso con
metà delle cifre equivale ad avere una cantina in cui ogni cassa pesa la metà.
In braccio ne porti due alla volta, quindi per gli stessi coperti i viaggi si
dimezzano, e i coperti serviti con ogni viaggio raddoppiano. Per questo
togliere bit ai pesi non serve soltanto a farli entrare in cantina: finché a
rallentarti sono le scale, fa anche arrivare prima la cena in tavola.

Dalla cantina, inoltre, non salgono soltanto le casse. Ogni coperto ha bisogno
anche di un piatto, di un bicchiere e delle posate, e questo carico cresce con
il numero dei coperti. Per uno o per quattro coperti non si avverte; per
duecentocinquantasei aggiunge un ottavo al carico delle casse, e ogni viaggio
serve meno coperti di quanti ne prometta il calcolo che conta soltanto le
casse. Quel calcolo resta valido finché i coperti sono pochi rispetto al peso
delle casse.

La domanda decisiva è allora quante operazioni si riescono a fare con ogni
viaggio in cantina, più che quante operazioni ci siano da fare in tutto. La
tabella dei conti per byte traduce questa domanda in numeri.

`````

`````{tab} Superiore

Consideriamo uno strato che moltiplica una matrice di pesi $n \times n$ per un
blocco di ingressi $n \times k$, dove $k$ è il numero di elementi elaborati
insieme. Le operazioni in virgola mobile sono $2 n^2 k$: per ogni casella del
risultato si eseguono $n$ moltiplicazioni e altrettante somme, da cui il
fattore due. È la convenzione con cui la {doc}`sezione su GEMM e tensor core
</GPU/gemm-e-tensor-core>` conta i FLOP. I byte letti dalla memoria sono invece
$n^2 b / 8$, dove $b$ è il numero di bit di ciascun peso, e non dipendono da
$k$, perché i pesi sono gli stessi per tutti gli elementi.

Il rapporto fra le due quantità,

$$
I = \frac{2 n^2 k}{n^2 b / 8} = \frac{16\,k}{b},
$$

è l’intensità aritmetica, la grandezza in ascissa nel modello roofline della
{doc}`sezione sulla gerarchia della memoria </GPU/gerarchia-memoria>`. Lo strato
è limitato dalla banda se $I$ sta sotto il ginocchio del roofline, cioè sotto il
rapporto fra la prestazione di picco e la banda della macchina, ed è limitato
dal calcolo se sta sopra. In particolare, con pesi a sedici bit l’espressione
si riduce a $I = k$, che è la colonna di destra della tabella dei conti per
byte.

Il calcolo fornisce due indicazioni. La prima è che $I$ non dipende dalla
larghezza dello strato. Questo però vale soltanto perché si contano i byte dei
pesi e non quelli degli ingressi e delle uscite, che sono $n k b / 8$
ciascuno: l’approssimazione vale quindi per $k \ll n$, e all’ultima riga della
tabella ($k = 256$ contro $n = 4096$) l’errore è già del dodici e mezzo per
cento.

La seconda indicazione, la più utile, è che dimezzare $b$ raddoppia $I$. Ne
segue che, nel regime limitato dalla banda e finché il traffico è dovuto ai
soli pesi, quantizzare non serve soltanto a far stare il modello in memoria,
ma può dimezzare il tempo di ogni passo. Il dimezzamento è il guadagno massimo,
perché la KV cache e gli ingressi non si dimezzano, e riportare i pesi scritti
con pochi bit alla precisione del calcolo richiede operazioni aggiuntive.

`````

```python
N = 4096                       # la larghezza di uno strato
BIT = 16                       # ogni peso in sedici bit

print(f"{'cose insieme':>13} {'conti':>16} {'byte letti':>12} {'conti per byte':>16}")
for k in (1, 4, 16, 64, 256):
    conti = 2 * N * N * k      # per ogni casella, n moltiplicazioni e n somme
    byte = N * N * BIT / 8     # i pesi si leggono una volta sola
    print(f"{k:>13} {conti/1e6:>11.0f} milioni {byte/1e6:>9.0f} MB "
          f"{conti/byte:>16.1f}")
```

```text
 cose insieme            conti   byte letti   conti per byte
            1          34 milioni        34 MB              1.0
            4         134 milioni        34 MB              4.0
           16         537 milioni        34 MB             16.0
           64        2147 milioni        34 MB             64.0
          256        8590 milioni        34 MB            256.0
```

La colonna dei byte letti non cambia mai: sono sempre gli stessi trentaquattro
megabyte di pesi, da leggere dalla memoria a ogni passo. La colonna dei conti,
invece, cresce in proporzione alla prima, quella delle cose insieme. L’ultima
colonna è il rapporto fra le due, cioè quanti conti si fanno per ogni byte
letto, e la {doc}`sezione sulla gerarchia della memoria
</GPU/gerarchia-memoria>` la chiama intensità aritmetica.

Se l’intensità è bassa, il processore resta fermo ad aspettare i dati, e un
processore più veloce non ridurrebbe il tempo. Con un’intensità alta, invece,
i dati fanno in tempo ad arrivare e il processore lavora senza aspettarli.

Quando un modello legge una domanda, ne elabora tutte le parole insieme. Se ad
esempio la domanda è di duecento parole (più precisamente di token, i pezzi in
cui il modello divide il testo), le cose insieme sono duecento, vicino
all’ultima riga della tabella. In quel caso, però, il lavoro è davvero limitato
dal calcolo soltanto se l’intensità supera il ginocchio della macchina, cioè il
valore oltre il quale il processore smette di aspettare i dati. A sedici bit
l’intensità è pari al numero di cose insieme, e il ginocchio si trova a 161
conti per byte su una A100 (80 GB PCIe) e a 295 su una H100 SXM: servono
quindi domande di centinaia di token, e non di decine.

Quando invece scrive la risposta, il modello procede una parola alla volta,
perché per scegliere ogni parola deve aver già scelto quella che la precede. Le
cose insieme sono allora una sola, e il calcolo si trova nella prima riga della
tabella.

Leggere la domanda e scrivere la risposta richiedono la stessa moltiplicazione
con lo stesso modello, eppure si trovano agli estremi opposti della tabella.
Se si trascurano, come nella tabella, i byte degli ingressi, il rapporto fra le
due intensità è pari alla lunghezza della domanda: con duecento parole,
scrivere è quasi duecento volte meno efficiente che leggere. La ragione non è
che l’operazione sia più difficile, ma che la stessa lettura di trentaquattro
megabyte di pesi serve a una parola sola invece che a duecento.

Per questo rendere il modello più piccolo riduce anche il tempo di risposta,
perché meno pesi da leggere vuol dire meno traffico, ma non basta: [finché si
scrive una parola alla volta, si resta nella prima riga della tabella,
qualunque sia la dimensione del modello]{.pt-matita}.

## Le tre risposte, e dove stanno

Tre idee rispondono alla seconda domanda senza modificare il modello. La
seconda e la terza applicano la lezione della tabella, perché aumentano il
numero di cose insieme; la prima ha un’origine diversa, ed evita di ripetere
un lavoro già fatto.

La prima idea è non eseguire due volte lo stesso calcolo. Per scegliere la
parola numero cinquecento, un modello che scrive testo rifarebbe i calcoli su
tutte le quattrocentonovantanove parole precedenti. Di ciascuna di quelle
parole, però, gli serve soltanto una coppia di vettori per strato (la chiave e
il valore), che è già stata calcolata quando la parola è stata scritta. Il
modello quindi la conserva invece di calcolarla di nuovo, come chi legge un
libro e ne tiene gli appunti in un taccuino, per non doverlo rileggere da capo
a ogni pagina.

Questi vettori conservati formano la KV cache, la cache delle chiavi e dei
valori. La {doc}`sezione su FlashAttention </GPU/flash-attention>` ha già
mostrato quanto pesa in memoria, e la {doc}`sezione sui grandi modelli
linguistici </Transformers/llm>` spiega come funziona durante la generazione,
nel capitolo sui Transformer, l’architettura di cui quei modelli sono fatti. La
KV cache, però, non risolve il problema dell’intensità aritmetica: elimina il
ricalcolo, ma il traffico dei pesi resta, e a questo si aggiunge quello della
cache stessa, che cresce a ogni parola scritta.

La seconda idea è raggruppare le richieste di più utenti (il *batching*).
Scrivere una parola per un solo utente colloca il calcolo nella prima riga
della tabella; scriverla nello stesso passo per duecentocinquantasei utenti lo
porta nell’ultima, perché i pesi si leggono una volta e servono a tutti. Per
questo un servizio che risponde a molti utenti costa, per ciascuno di loro,
molto meno di un servizio che risponde a uno solo. La {doc}`sezione su LLMOps
</MLOps/llmops>` lo descrive insieme alla gestione delle richieste che
arrivano nello stesso momento e alla memoria che ciascuna occupa.

La terza idea è far proporre le parole successive a un modello piccolo e farle
correggere a quello grande. Il modello piccolo scrive una bozza di qualche
parola; il modello grande le verifica tutte in una sola passata, cioè
elaborando insieme l’intera bozza invece che una parola sola. Ne accetta le
parole fino alla prima che rifiuta, e al posto di quella mette una parola sua.

In questo modo ogni passata del modello grande produce almeno una parola e, se
la bozza è buona, ne produce parecchie al costo di una sola. Il tempo sprecato
dal modello piccolo è poco, e il testo che ne esce ha la stessa distribuzione
del testo che avrebbe scritto il modello grande da solo. Questa tecnica è la
**decodifica speculativa** (*speculative decoding*), e la descrive la
{doc}`sezione su LLMOps </MLOps/llmops>`, con la figura che mostra la parte
accettata della bozza e il punto in cui il modello grande la tronca.

Queste tre idee non sono le sole risposte. Altre modificano il modello o il
modo di calcolarlo: l’attenzione con meno teste per le chiavi e i valori
riduce le dimensioni della cache ({doc}`sezione sull’attenzione in pratica
</Transformers/attenzione-in-pratica>`), la mixture of experts fa passare ogni
parola attraverso una parte soltanto dei parametri ({doc}`sezione sulla
mixture of experts </Transformers/mixture-of-experts>`), e FlashAttention
riduce i byte che l’attenzione sposta ({doc}`sezione su FlashAttention
</GPU/flash-attention>`). Le tre leve del capitolo, inoltre, ricompaiono
applicate al servizio nella sezione «Comprimere per servire» di
{doc}`LLMOps </MLOps/llmops>`.

`````{tab} Elementare

```{admonition} Da ricordare
:class: important
- Entrare in memoria e rispondere in fretta sono due problemi diversi. Le tre
  leve del capitolo risolvono il primo, e aiutano il secondo solo
  indirettamente.
- La ragione è che leggere i pesi dalla memoria richiede sempre lo stesso
  tempo, che li si usi per un elemento solo o per duecento insieme. Un modello
  che legge una domanda di duecento parole le elabora tutte insieme; quando
  scrive la risposta procede una parola alla volta, e deve rifare la stessa
  lettura per ogni singola parola.
- Al secondo problema rispondono tre idee che non modificano il modello:
  conservare i calcoli già fatti invece di rifarli (la KV cache, nel
  {doc}`capitolo sui Transformer </Transformers/overview>`), servire molti
  utenti insieme, perché i pesi letti una volta valgono per tutti (nel
  {doc}`capitolo su MLOps </MLOps/overview>`), e far scrivere una bozza a un
  modello piccolo, che il modello grande controlla tutta in una volta (la
  decodifica speculativa, anche questa nel capitolo su MLOps).
```

`````

`````{tab} Superiore

```{admonition} Da ricordare
:class: important
- L’intensità aritmetica di uno strato $n \times n$ applicato a un blocco
  $n \times k$ vale $16k/b$, cioè $k$ a sedici bit: le operazioni crescono con
  $k$, i byte dei pesi no. L’indipendenza da $n$ vale soltanto finché si
  trascurano i byte degli ingressi e delle uscite, un’approssimazione lecita
  per $k \ll n$.
- La generazione autoregressiva, che scrive una parola alla volta, impone
  $k = 1$ a ogni passo ed è quindi strutturalmente limitata dalla banda: a
  sedici bit $I = 1$, mentre sugli acceleratori il ginocchio è dell’ordine
  delle centinaia (161 su A100, 295 su H100). L’elaborazione del testo in
  ingresso ha invece $k$ pari alla lunghezza della sequenza, ed è limitata dal
  calcolo solo quando $k$ supera il ginocchio. Si tratta dello stesso modello
  in due regimi diversi, e per questo le due fasi si misurano con due
  grandezze separate.
- Le tre tecniche a modello invariato abbassano il costo di ogni parola
  scritta, ma agiscono su lati diversi del rapporto $I$. Il raggruppamento
  delle richieste e la decodifica speculativa alzano $k$ a parità di byte dei
  pesi letti; la decodifica speculativa lo fa verificando in parallelo una
  bozza prodotta da un modello meno costoso e, grazie alla regola di
  accettazione e rifiuto, non cambia la distribuzione di uscita. La KV cache
  agisce in senso contrario: elimina le operazioni del ricalcolo e aggiunge i
  byte della cache, che crescono con il contesto, e quindi abbassa l’intensità
  aritmetica del passo di decodifica invece di alzarla. Resta comunque
  vantaggiosa, perché per ogni posizione del contesto elimina proiezioni
  dell’ordine di $n^2$ operazioni e aggiunge la lettura di due vettori
  dell’ordine di $n$ numeri, dove $n$ è la larghezza dello strato.
- Nessuna delle tre modifica il modello, e per questo sono trattate altrove:
  la KV cache nella {doc}`sezione sui grandi modelli linguistici
  </Transformers/llm>`; il raggruppamento delle richieste e la decodifica
  speculativa nella {doc}`sezione su LLMOps </MLOps/llmops>`; il modo di
  misurare separatamente i due regimi nella {doc}`sezione sulle metriche di
  servizio </MLOps/metriche-di-servizio>`, entrambe nel capitolo su MLOps.
  Altre risposte modificano il modello o il kernel: l’attenzione con meno
  teste per le chiavi e i valori, la mixture of experts, FlashAttention.
```

`````

[Ciascuna delle tre leve del capitolo ha un costo]{.pt-matita}, e conoscere
quel costo conta più che conoscere l’elenco delle tecniche. Arrotondare a otto
bit sposta l’uscita di uno strato dell’uno per cento, e arrotondare a quattro
la sposta molto di più; soltanto la prova sul modello dice quanto questo
spostamento costi in accuratezza. Potare novanta pesi su cento fa perdere un
punto di accuratezza e, sulla moltiplicazione densa che quasi tutti eseguono,
non fa guadagnare nemmeno un millisecondo. Chi imita un maestro, infine, ne
eredita anche gli errori, e imitare un maestro che sbaglia dà un risultato
peggiore che non averne nessuno. Il costo cambia da un modello all’altro, e chi
adotta una di queste leve senza valutarne l’effetto sul modello che usa
sceglie alla cieca.

Il calcolo dell’intensità aritmetica riguarda un solo strato, mentre un modello
vero ne ha decine, disposti uno dopo l’altro. Il {doc}`capitolo sul deep
learning </DeepLearning/overview>` spiega, fin dalla sua prima pagina e sotto
il titolo «Profondo, non solo largo», perché una rete sia fatta di molti strati
sottili invece che di un solo strato largo.
