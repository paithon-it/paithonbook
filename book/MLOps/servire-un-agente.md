---
titolo_ricerca: "Servire un agente: richieste che aspettano"
descrizione: "Perché servire un agente è diverso dal servire un modello: molte
  chiamate per una richiesta, attese degli strumenti, priorità e scelta della
  replica."
---
# Servire un agente: richieste che aspettano

Una calcolatrice risponde in meno di un millesimo di secondo, mentre una
persona che legge la risposta di un modello e scrive la domanda successiva può
impiegare più di un minuto. Fra questi due estremi stanno una ricerca su
Wikipedia, che in media restituisce il risultato in meno di un secondo, e una
mossa in una casa simulata, che richiede un decimo di secondo.

Reyna Abhyankar, Zijian He e i loro colleghi dell'Università della California a
San Diego hanno studiato che cosa accade durante queste attese al **server**, il
programma che esegue il modello e risponde alle richieste, detto anche motore
d'inferenza. Hanno considerato sei casi in cui la generazione del testo si
interrompe per attendere una risposta dall'esterno: la calcolatrice in un
problema di aritmetica, le ricerche su Wikipedia, la casa simulata di ALFWorld,
la conversazione con una persona, un modello che genera immagini e un modello
che legge il testo ad alta voce {cite}`abhyankar2024infercept`.

I server di allora, compreso vLLM, quello descritto in {doc}`LLMOps
</MLOps/llmops>`, trattavano l'interruzione come la fine della richiesta.
Scartavano la **KV cache**, gli appunti in cui il modello conserva ciò che ha
calcolato sul testo già letto, e quando lo strumento rispondeva ricevevano una
richiesta nuova, da rileggere dall'inizio. Su un carico misto, che mescolava i
sei tipi di interruzione, il modello impiegava fra il 37 e il 40% del suo tempo
di calcolo a ricostruire la cache di contesti che aveva già elaborato.

Anche le altre due soluzioni più ovvie sprecavano risorse, in modi diversi. Se
si conservava la cache durante l'attesa, per più del 60% del tempo quasi metà
della memoria della scheda restava occupata da richieste ferme. Se invece la si
spostava nella memoria del computer in cui la scheda è montata (l'host), con
trasferimenti che bloccano il calcolo, più di un quarto del tempo trascorreva
nell'attesa di quei trasferimenti. Il lavoro, presentato nel 2024 alla
conferenza ICML con il nome di InferCept, parte da queste tre strade e dai loro
sprechi: nessuna delle tre conviene in ogni caso.

Il continuous batching descritto in LLMOps e le misure di {doc}`Misurare un
servizio </MLOps/metriche-di-servizio>` considerano le richieste una per una. Le
richieste di un agente, invece, dipendono l'una dall'altra, diventano più lunghe
a ogni passo e sono separate da attese.

## Un programma, molte chiamate

Visto dal server, il {doc}`ciclo dell'agente </Agenti/agenti-e-tool-use>` è
una successione di chiamate, ciascuna delle quali gli arriva come una
richiesta. A ogni chiamata il modello legge il
contesto, genera un ragionamento e una richiesta di strumento, e si ferma;
l'harness esegue lo strumento e ne aggiunge il risultato al contesto, che la
chiamata successiva legge per intero. Alla chiamata $j$ il modello riceve un
contesto di $L_j$ token e ne genera $o_j$; lo strumento impiega $t_j$ secondi e
restituisce $r_j$ token, quindi la chiamata successiva legge
$L_{j+1} = L_j + o_j + r_j$ token. Ad esempio, con 1.000 token di contesto, 50
generati e 200 di risultato, la chiamata successiva ne legge 1.250.

Le chiamate dipendono l'una dall'altra, perché la chiamata $j + 1$ non può
partire finché la $j$ non è terminata e lo strumento non ha risposto. Il
contesto, intanto, cresce: finché l'harness non lo riscrive (ad esempio
compattandolo, o sostituendo con una riga l'esito ormai vecchio di uno
strumento), ogni chiamata contiene la precedente come prefisso.

Infine, le pause fra una chiamata e la successiva differiscono di ordini di
grandezza. Hanchen Li e colleghi, ad esempio, hanno esaminato cento
esecuzioni di un agente che corregge difetti reali di programmi, tratti dalla
raccolta SWE-bench. Un compito richiede in media 10,9 iterazioni del ciclo, e
l'esecuzione di uno strumento dura in media 925 millisecondi, con una
deviazione standard (lo scarto tipico dalla media) di 3.550 millisecondi, quasi
quattro volte la media: segno che alcune chiamate agli strumenti durano
moltissimo {cite}`li2025continuum`.

L'insieme delle chiamate che un agente compie per svolgere un compito, con le
dipendenze fra di esse, prende il nome di **programma**. Un programma è una
catena di chiamate e di interruzioni, oppure un grafo quando l'agente lancia
più chiamate in parallelo {cite}`luo2025autellix`. [Il motore, però, vede
soltanto richieste, e non ha un modo sicuro di sapere che due di esse
appartengono allo stesso programma]{.pt-matita}. Autellix e Continuum (il
lavoro di Li e colleghi), due sistemi progettati per servire agenti, risolvono
il problema nel modo più semplice: il cliente apre una sessione, o dichiara un
programma, e ne allega l'identificativo a ogni chiamata.

Con questa informazione il motore può decidere che cosa fare della KV cache di
un programma fermo in attesa di uno strumento, a quale programma dare la
precedenza e a quale replica (copia del modello) inviare la chiamata che arriva
quando lo strumento ha risposto. Il {doc}`conto di un compito
</Harness/il-conto>` considerava le stesse chiamate dal punto di vista di chi le
paga; per chi gestisce le schede, invece, la risorsa che conta è la memoria.

## Mentre lo strumento lavora

Quando una chiamata termina con una richiesta di strumento, la sua KV cache
tornerà utile dopo la risposta dello strumento, ma nel frattempo non serve a
nessuno. La si può conservare nella memoria della scheda (*preserve*); la si
può scartare e, al ritorno, ricostruire rileggendo tutto il contesto in un
colpo solo (*discard*); oppure la si può spostare nella memoria dell'host e
riportare nella scheda al ritorno (*swap*). Le ultime due strade sono quelle
con cui vLLM, in {doc}`Quando la memoria finisce </MLOps/metriche-di-servizio>`,
riprende una sequenza sospesa per mancanza di memoria. Là però era lo
scheduler (il componente che sceglie quali richieste far avanzare) a decidere
la durata dell'attesa; qui la decide uno strumento.

InferCept confronta le tre strade con un'unità di misura sola: la memoria della
scheda lasciata inutilizzata, moltiplicata per il tempo in cui resta tale,
espressa in gigabyte-secondi (GB·s). Un gigabyte fermo per due secondi e
due gigabyte fermi per un secondo sono lo stesso spreco, perché in entrambi i
casi quella memoria avrebbe potuto ospitare altre richieste nel batch. Questo
modo di contare vale quando ci sono richieste in attesa di un posto: se nessuno
aspetta, conservare la cache non spreca nulla. Lo spreco, poi, non riguarda
soltanto la richiesta interrotta. Mentre la scheda ricostruisce una cache, o la
copia con un trasferimento che blocca il calcolo, restano ferme anche le altre
richieste del batch, e la loro memoria è sprecata quanto quella della richiesta
interrotta.

Un calcolo a numeri tondi misura questo spreco per una richiesta di 2.000 token
ferma in attesa per quattro durate diverse, e cerca la soglia oltre la quale
conservare la cache smette di convenire. Il modello ha sette miliardi di
parametri, le altre richieste occupano trenta gigabyte di cache, e si
considerano l'attenzione multi-testa piena (MHA) e la GQA, la variante descritta
in {doc}`L'attenzione in pratica </Transformers/attenzione-in-pratica>`, che in
questo esempio conserva per ogni token un quarto dei dati di cache.

```python
# Un conto a numeri tondi, non una misura: lo spreco di memoria per tempo di
# una richiesta ferma ad aspettare uno strumento, con le tre strade, quando
# altre richieste aspettano posto (senza coda, conservare non costa niente).
N_P = 7e9          # parametri del modello
P_EFF = 5e14       # FLOP al secondo che la scheda tiene in prefill
B_HOST = 25e9      # byte al secondo fra la memoria dell'host e la scheda
ALTRI = 30e9       # byte di KV cache delle altre richieste in corso
KIB = 1024

def sprechi(n, t, m_kv):
    """GB·s sprecati da n token di contesto fermi per t secondi."""
    propria = n * m_kv                    # i byte della sua KV cache
    t_ric = 2 * N_P * n / P_EFF           # un prefill per ricostruirla
    t_viaggio = propria / B_HOST          # un passaggio fra host e scheda
    conserva = t * propria
    scarta = t_ric * (propria + ALTRI)    # gli altri aspettano il ricalcolo
    sposta = 2 * t_viaggio * (propria + ALTRI)   # uscita e rientro
    return conserva / 1e9, scarta / 1e9, sposta / 1e9

n = 2000
for nome, m_kv in [("MHA", 512 * KIB), ("GQA", 128 * KIB)]:
    print(f"{nome}: {n * m_kv / 1e9:.2f} GB di cache, ricalcolo "
          f"{2 * N_P * n / P_EFF * 1000:.0f} ms, viaggio "
          f"{n * m_kv / B_HOST * 1000:.1f} ms")
    for t in [0.01, 0.5, 5, 30]:
        c, s, p = sprechi(n, t, m_kv)
        scelta = min([(c, "conserva"), (s, "scarta"), (p, "sposta")])[1]
        print(f"  pausa {t:>5} s  conserva {c:6.3f}  scarta {s:4.2f}  "
              f"sposta {p:4.2f} GB·s: {scelta}")
    _, s, p = sprechi(n, 0.0, m_kv)
    print(f"  soglia {min(s, p) / (n * m_kv / 1e9):.2f} s")
```

```text
MHA: 1.05 GB di cache, ricalcolo 56 ms, viaggio 41.9 ms
  pausa  0.01 s  conserva  0.010  scarta 1.74  sposta 2.60 GB·s: conserva
  pausa   0.5 s  conserva  0.524  scarta 1.74  sposta 2.60 GB·s: conserva
  pausa     5 s  conserva  5.243  scarta 1.74  sposta 2.60 GB·s: scarta
  pausa    30 s  conserva 31.457  scarta 1.74  sposta 2.60 GB·s: scarta
  soglia 1.66 s
GQA: 0.26 GB di cache, ricalcolo 56 ms, viaggio 10.5 ms
  pausa  0.01 s  conserva  0.003  scarta 1.69  sposta 0.63 GB·s: conserva
  pausa   0.5 s  conserva  0.131  scarta 1.69  sposta 0.63 GB·s: conserva
  pausa     5 s  conserva  1.311  scarta 1.69  sposta 0.63 GB·s: sposta
  pausa    30 s  conserva  7.864  scarta 1.69  sposta 0.63 GB·s: sposta
  soglia 2.42 s
```

Con l'attenzione multi-testa piena la cache occupa 1,05 GB, e per ricostruirla
servono 56 millisecondi di prefill. Se la cache si scarta, lo spreco viene
quasi tutto dai trenta gigabyte delle altre richieste, che restano ferme per
quei 56 millisecondi. Questo spreco vale 1,74 GB·s, e diventa più piccolo di
quello della conservazione quando la pausa supera 1,66 secondi: è la soglia alla
quale
i due sprechi si equivalgono, e si ottiene dividendo 1,74 GB·s per 1,05 GB. Il
trasferimento non conviene mai: due viaggi da 41,9 millisecondi durano più di
un ricalcolo da 56, e il suo spreco è di 2,60 GB·s contro 1,74.

Con la GQA la cache occupa un quarto di quella dell'attenzione piena e i viaggi
durano 10,5 millisecondi. In questo caso, oltre 2,42 secondi di pausa conviene
spostare la cache (0,63 GB·s) piuttosto che scartarla (1,69). [Le attese della
calcolatrice, di Wikipedia e della casa simulata stanno sotto le soglie di
questo calcolo, mentre una persona che risponde mezzo minuto dopo sta ben al di
sopra]{.pt-matita}. La {numref}`fig-kv-in-attesa` mostra la memoria della
scheda durante una pausa di cinque secondi, con una corsia per ciascuna strada.

```{figure} ../figures/kv-in-attesa.svg
:name: fig-kv-in-attesa
:alt: "Tre corsie, una per strada, per una richiesta da 2.000 token con l'attenzione multi-testa piena, con il tempo in orizzontale e la memoria della scheda in verticale; sotto ciascuna, una striscia più bassa per la memoria dell'host. In ogni corsia una richiesta genera, si ferma per cinque secondi ad aspettare uno strumento e riprende, mentre altre richieste occupano il resto della memoria e una aspetta alla porta. Nella prima corsia la cache della richiesta ferma resta al suo posto per tutta la pausa, tratteggiata, e la richiesta alla porta non entra: 5,24 GB·s sprecati. Nella seconda la cache se ne va all'inizio della pausa e la richiesta alla porta entra nel posto liberato; al ritorno dello strumento la richiesta aspetta che quel posto si liberi, poi il ricalcolo ferma tutte le richieste del batch, tratteggiate per la sua durata: 1,74 GB·s. Nella terza la cache scende nella striscia dell'host, la richiesta alla porta entra allo stesso modo, e la cache risale quando il posto si libera; ogni viaggio ferma il batch: 2,60 GB·s. Le durate del ricalcolo e dei viaggi sono allargate per renderle visibili."
:width: 95%

La memoria della scheda mentre una richiesta da 2.000 token attende uno
strumento per cinque secondi: la cache che resta ferma, la cache scartata che al
ritorno ferma il batch durante il ricalcolo, la cache che scende nella memoria
dell'host e poi risale. Il tratteggio rappresenta lo spreco di memoria per
tempo; il ricalcolo e i viaggi, che durano decine di millisecondi, sono
allargati per renderli visibili.
```

`````{tab} Elementare

Torna nella sala del maître di {doc}`LLMOps </MLOps/llmops>`. Le sedie sono la
memoria della scheda, ogni comitiva è una richiesta, e a ogni giro il cameriere
porta una portata a tutti i tavoli pronti. Stasera alla porta c'è la fila. A
metà cena una comitiva di quattro persone esce a fare una telefonata e aspetta
una risposta: è lo strumento che lavora. Nessuno sa quanto resterà fuori. Sul
tavolo resta tutto ciò che la cena ha lasciato fin lì, i bicchieri dei vini già
serviti e i piatti già passati, ed è guardando quella tavola che il cameriere
saprà da dove riprendere. Quella tavola è la KV cache.

Il maître misura il danno in sedie-minuto: il numero di sedie su cui nessuno
sta mangiando, moltiplicato per i minuti in cui restano così. Se lascia il
tavolo com'è, quattro sedie restano vuote per tutta la telefonata mentre la fila
aspetta: con una telefonata di cinque minuti, il danno è di venti sedie-minuto.

Se sparecchia, la fila può entrare, ma quando la comitiva torna il cameriere
deve riapparecchiare. Lo fa seguendo la comanda, che non è andata persa (è il
testo della conversazione), e rimette tutto sul tavolo in un colpo solo, molto
più in fretta di quanto sia durata la cena; nel frattempo, però, il giro si
ferma per tutta la sala. Ad esempio, se le altre sedie occupate sono centosedici
e riapparecchiare richiede un minuto, per quel minuto restano ferme le quattro
sedie della comitiva e le altre centosedici: in tutto centoventi sedie-minuto,
quante ne spreca un tavolo lasciato vuoto per mezz'ora. Per una telefonata più
corta di mezz'ora il maître lascia il tavolo com'è; per una più lunga
sparecchia.

Tutto questo vale perché alla porta c'è la fila. Se nessuno aspettasse, il
tavolo lasciato com'è non toglierebbe il posto a nessuno, e sparecchiare sarebbe
soltanto una fatica inutile.

Il maître può anche caricare la tavola su un carrello e parcheggiarlo nel
magazzino accanto, che è la memoria dell'host: lì il posto c'è, ma per
arrivarci si passa da una porta stretta. Se a spingere il carrello è il
cameriere, il giro si ferma sia all'uscita sia al rientro. È la stessa scelta
che il copista di {doc}`Misurare un servizio </MLOps/metriche-di-servizio>`
faceva fra rifare gli appunti e portarli in archivio, e si decide allo stesso
modo. Il tempo per riapparecchiare non dipende da quanti bicchieri lascia ogni
portata, perché il cameriere segue la comanda, come il copista rifaceva gli
appunti dalle righe dell'atto; il carrello, invece, pesa quanto la tavola che
porta. Nel locale in cui ogni portata lascia quattro bicchieri, come le quattro
righe di appunti del copista, si fa prima a riapparecchiare; in quello in cui
ne lascia uno solo, per le telefonate lunghe conviene il carrello.

Delle telefonate che conosce il maître sa già quanto durano; per le altre
guarda l'orologio, e più a lungo la comitiva resta fuori, più lui si convince
che ci resterà ancora. Quella sera due accorgimenti cambiano i suoi calcoli. Il
primo è il commis, l'aiutante di sala, che spinge il carrello mentre il
cameriere fa il giro: così il carrello non ferma più nessuno, ma il commis può
fare un solo viaggio per giro, e il maître gli affida i tavoli che, lasciati
com'erano o sparecchiati, sprecherebbero più sedie-minuto. Il secondo è che il
cameriere riapparecchia i tavoli sparecchiati un pezzo alla volta, con le mani
che il giro gli lascia libere, perché a ogni tavolo porta un piatto solo. Ora
che riapparecchiare rallenta appena il giro, sparecchiare conviene già con
telefonate più brevi. Quando la comitiva rientra, infine, il maître la fa
sedere prima dei clienti arrivati dopo di lei.

`````

`````{tab} Superiore

Siano $L$ il numero di token di contesto della richiesta interrotta,
$m_{\text{kv}}$ i byte di KV cache per token, $t_{\text{s}}$ la durata
dell'interruzione (la $t_j$ del ciclo dell'agente), $M_{\text{altri}}$ i byte di
cache delle altre richieste in corso, $\Delta(n)$ il tempo che $n$ token di
ricalcolo aggiungono a un'iterazione e
$t_{\text{sw}}(L) = L\,m_{\text{kv}}/B_{\text{host}}$ la durata di un
trasferimento fra scheda e host in un verso. InferCept assegna a ciascuna strada
uno spreco $S$, misurato in memoria per tempo {cite}`abhyankar2024infercept`:

$$
\begin{aligned}
S_{\text{cons}} &= t_{\text{s}}\, L\, m_{\text{kv}}, \\
S_{\text{scar}} &= \Delta(L)\,\bigl(L\, m_{\text{kv}} + M_{\text{altri}}\bigr), \\
S_{\text{spos}} &= 2\, t_{\text{sw}}(L)\,\bigl(L\, m_{\text{kv}} + M_{\text{altri}}\bigr).
\end{aligned}
$$

Nello scarto il primo termine è la memoria della richiesta durante la
ricostruzione, il secondo quella delle richieste in corso, ferme per il tempo
aggiunto all'iterazione; nello spostamento gli stessi termini valgono per un
trasferimento sincrono, all'uscita e al rientro. Le tre formule suppongono che
la memoria sia contesa, con richieste in attesa di un posto (senza coda,
$S_{\text{cons}} = 0$). In presenza di una cache dei prefissi, scartare vuol
dire rendere rimovibili i blocchi della cache. Se il prefill è compute-bound,
si ha $\Delta(L) \approx 2N_pL/P_{\text{eff}}$, dove il numero di parametri
$N_p$, i FLOP al secondo in prefill $P_{\text{eff}}$ e la banda
$B_{\text{host}}$ sono quelli di {doc}`Quando la memoria finisce
</MLOps/metriche-di-servizio>`. Ne segue che conservare conviene finché
$t_{\text{s}} < t^*$, con

$$
t^* = \frac{\min(S_{\text{scar}}, S_{\text{spos}})}{L\, m_{\text{kv}}}
= \min\!\Bigl(\frac{2N_p}{P_{\text{eff}}},\ \frac{2\,m_{\text{kv}}}{B_{\text{host}}}\Bigr)
\Bigl(L + \frac{M_{\text{altri}}}{m_{\text{kv}}}\Bigr).
$$

In regime saturo la soglia è lineare in $L$, con un'intercetta proporzionale al
carico espresso in token, $M_{\text{altri}}/m_{\text{kv}}$, che domina quando
la scheda è piena. Il rapporto fra i due argomenti del minimo coincide con
quello fra il tempo del ricalcolo e il tempo del trasferimento contato nei due
versi: vale 0,67 per l'attenzione piena e 2,7 per la GQA con i valori del
calcolo a numeri tondi, e cresce con $N_p/m_{\text{kv}}$. Con un modello da
settanta miliardi di parametri che usa la GQA il rapporto supera dieci, e
spostare costa molto meno di scartare; le misure degli autori lo confermano, e
in quel caso anche conservare va meglio dello scarto.

Il calcolo suppone che la durata dell'interruzione sia nota, che il ricalcolo
avvenga in un'iterazione sola e che il trasferimento sia sincrono; InferCept
allenta le tre ipotesi. Per gli strumenti profilati la durata è quella misurata
in anticipo; per quelli molto variabili o non profilati la si stima con il
tempo trascorso, $\hat{t}_{\text{s}} = t_{\text{ora}} - t_{\text{chiamata}}$,
che cresce con l'attesa, e con essa cresce lo spreco previsto della
conservazione. Sul carico misto questa stima porta al 93% delle prestazioni di
un oracolo che conosce le durate esatte. Il ricalcolo si divide in $q$ pezzi,
ciascuno grande quanto $n_{\text{sat}}$ meno la dimensione del batch in corso,
dove $n_{\text{sat}}$, misurato in anticipo, è il numero di token di query oltre
il quale l'iterazione si allunga senza che il throughput cresca:

$$
S'_{\text{scar}} = \frac{\Delta(L)\, L\, m_{\text{kv}}}{2}
+ q\, \Delta(L/q)\, M_{\text{altri}}.
$$

Il primo termine si dimezza perché la memoria ricostruita cresce un pezzo alla
volta, a condizione che le $q$ iterazioni del ricalcolo durino insieme circa
quanto il ricalcolo intero, $\Delta(L)$. Il secondo resta piccolo perché, sotto
la saturazione, ogni pezzo usa capacità di calcolo che il decode lasciava
inutilizzata. Il trasferimento si esegue in pipeline, strato per strato e a
pezzi di al più $n_{\text{sw}}$ token per iterazione, dove
$t_{\text{sw}}(n_{\text{sw}})$ è pari alla durata dell'iterazione. Entro questo
limite il trasferimento non ferma nessuna richiesta, e nelle misure elimina il
96% dello spreco del trasferimento sincrono. Infine, la scelta si fa richiesta
per richiesta. La capacità di trasferimento in uscita va alle richieste in
ordine decrescente di $S = \min(S_{\text{cons}}, S'_{\text{scar}})$; le altre
richieste si conservano o si scartano secondo il minimo, e al rientro si servono
nell'ordine d'arrivo originale.

`````

Quando la durata dello strumento è nota da misure fatte in anticipo e la
decisione è di conservare, InferCept tiene la cache finché la chiamata
successiva non arriva. Gli autori di Continuum vi trovano due lacune
{cite}`li2025continuum`. La prima riguarda le richieste rimosse dalla memoria,
quelle la cui cache è stata scartata o spostata nell'host: quando lo strumento
risponde, una di queste non riparte subito, nemmeno se la sua cache è già
pronta nell'host, perché deve aspettare che le richieste entrate al suo posto
liberino memoria; e questa attesa si ripete a ogni iterazione del programma.

La seconda lacuna è che le durate di uno stesso strumento sono molto disuguali.
Nelle tracce di esecuzione studiate per Continuum, ad esempio, il 10% più lento
delle chiamate a uno
strumento che scarica pagine web occupa il 52,5% del tempo complessivo
trascorso in quello strumento. Una cache conservata per uno strumento che supera
la durata prevista tiene quindi ferma la memoria per un tempo che nessuno aveva
messo in conto. Continuum fissa allora la cache per un **tempo di vita**
(*time to live*), una durata massima allo scadere della quale la cache si libera
da sola. Ciò che distingue Continuum è il modo in cui sceglie questa durata: a
partire dalle durate già osservate per quello strumento e dall'attesa che la
richiesta subirebbe al rientro.

`````{tab} Elementare

In un altro ristorante il maître si comporta diversamente. Tiene un quaderno in
cui annota, sera dopo sera, quanto sono durate le telefonate di ogni tipo:
quelle alla centrale dei taxi durano quasi sempre meno di quattro minuti, quelle
di famiglia da cinque minuti a un'ora. A ogni comitiva che esce promette di
tenere il tavolo per un certo numero di minuti. Allo scadere, se la comitiva non
è tornata, sparecchia comunque, così una telefonata che non finisce più gli fa
perdere al massimo quei minuti.

Per scegliere quanti minuti promettere, il maître mette su un piatto della
bilancia le sedie che il tavolo tiene bloccate per tutto il tempo promesso. È
una stima prudente, perché se la comitiva torna prima, da quel momento è lei a
usare le sedie. Sull'altro piatto mette ciò che si risparmia se la comitiva
torna in tempo: la tavola che non bisogna rifare e l'attesa al rientro. Chi ha
perso il tavolo, infatti, quando torna deve aspettare che si liberi un posto,
anche se nella fila passa per primo: i posti sono occupati da altri clienti,
che non si alzano prima di aver finito. E questo si ripete a ogni telefonata.

Ad esempio, il tavolo ha quattro sedie, e una comitiva che torna in tempo fa
risparmiare quaranta sedie-minuto. Se nove telefonate su dieci di quel tipo
finiscono entro quattro minuti, promettere quattro minuti costa sedici
sedie-minuto e ne fa risparmiare in media trentasei, con un guadagno di venti.
Promettere un'ora copre tutte le telefonate, ma costa duecentoquaranta
sedie-minuto per risparmiarne quaranta. Il maître promette quattro minuti.

Quanto pesi l'attesa al rientro dipende dal locale. Dove tutti prendono lo
stesso menù, chi rientra dopo molte portate è vicino al dolce: farlo sedere
subito gli permette di finire prima e di liberare presto il posto. Dove le
portate già mangiate non dicono niente su quante ne mancano, farlo passare
avanti non accorcia nulla, e sul piatto della bilancia resta soltanto la tavola
che non bisogna rifare. Chi rientra in tempo si siede di nuovo senza fare la
fila, e fra quelli in fila il maître fa entrare prima chi è arrivato prima al
ristorante. Una sera i tavoli occupati e quelli promessi riempiono la sala, e
dalla porta non può entrare più nessuno: allora il maître libera il tavolo
promesso alla comitiva arrivata per ultima.

`````

`````{tab} Superiore

Si consideri una richiesta che si interrompe con una chiamata allo strumento
$f$, e siano $\mathrm{Mem}$ la memoria occupata dalla sua cache, $\bar{M}$ la
memoria media delle richieste attive e $u = \mathrm{Mem}/\bar{M}$ il numero di
richieste medie che la cache esclude dalla scheda. Continuum misura costi e
benefici in tempo di completamento sommato sui programmi e suppone, come
InferCept, che in coda ci sia sempre una richiesta in attesa di quel posto.
Fissare la cache per un tempo di vita $T$ costa $u\,T$, cioè un ritardo $T$ per
ciascuna delle $u$ richieste escluse. Se lo strumento dura $X$, il costo atteso
è, a rigore, $u\,\mathbb{E}[\min(X, T)]$, di cui $u\,T$ è un maggiorante
prudente: usarlo porta a scegliere un tempo di vita più breve. Se la chiamata
successiva arriva entro $T$, il beneficio è

$$
\mathrm{Ben} = u\, t_{\text{rip}} + \zeta\, \frac{\bar{w}}{\bar{M}}\, \mathrm{Mem}
= u\,\bigl(t_{\text{rip}} + \zeta\, \bar{w}\bigr),
$$

dove $t_{\text{rip}}$ è il tempo necessario a ricostruire la cache (con un
prefill o ricaricandola dall'host), che ritarda le $u$ richieste escluse, e
$\bar{w}$ è la media mobile dell'attesa in coda delle richieste rimosse dalla
memoria. Questa attesa la subisce il programma stesso, e gli autori la
riscalano con lo stesso rapporto fra la memoria della cache e quella media.
Siano $J$ il numero di chiamate di un programma e $k$ quello delle chiamate già
servite. Il fattore $\zeta = -\mathrm{Corr}(k, J - k)$ (la $\eta$ del lavoro
originale) misura quanto il carico abbia memoria nel senso della probabilità,
cioè quanto le chiamate già servite dicano su quelle che restano. Il fattore
vale 1 se tutti i programmi hanno lo stesso numero di chiamate: in quel caso
chi ha fatto più iterazioni è più vicino alla fine, e non fargli perdere il
posto in coda approssima la regola che serve per primo il lavoro più corto.
Vale 0 se il numero di chiamate ha distribuzione geometrica, e allora l'attesa
evitata scompare dal beneficio. Il tempo di vita massimizza il beneficio atteso
netto,

$$
T^* = \arg\max_{T}\ F_f(T)\,\bigl(t_{\text{rip}} + \zeta\,\bar{w}\bigr) - T,
\qquad
F_f(T) = \frac{1}{|\mathcal{S}_f|}\sum_{t \in \mathcal{S}_f} \mathbb{1}[t \le T],
$$

dove $\mathcal{S}_f$ è l'insieme delle durate già osservate per lo strumento
$f$ (gli intervalli fra la fine di una chiamata e l'arrivo della successiva
dello stesso programma). Il fattore $u$ si semplifica, e il massimo si
cerca fra le durate osservate, zero compreso. Allo scadere del tempo di vita la
cache si libera, a meno che la chiamata successiva non sia già in coda. La coda
d'attesa mette prima le richieste sospese per mancanza di memoria, poi quelle
con la cache ancora fissata, poi le altre, e dentro ciascun gruppo segue
l'ordine d'arrivo del programma. Quando la memoria è tutta fissata e nessuna
richiesta riesce a entrare, si libera la cache del programma arrivato per
ultimo.

`````

## Chi servire prima

A ogni iterazione lo scheduler di un motore decide quali richieste entrano nel
batch, e la regola predefinita di vLLM è l'ordine d'arrivo delle richieste
(FCFS, *first come, first served*). Per un agente, però, conta il tempo del
programma intero, dalla prima chiamata all'ultima, e l'ordine d'arrivo delle
richieste non ne tiene conto. Ogni nuova chiamata di un programma lungo entra
in coda come una richiesta qualunque; così un programma corto, che a sua volta
fa più di una chiamata, trova davanti a sé le chiamate del programma lungo ogni
volta che ne invia una. Autellix chiama questo fenomeno **blocco in testa alla
coda a livello di programma** (*head-of-line blocking*: chi sta davanti nella
fila ferma tutti quelli che stanno dietro). Somiglia all'effetto che, in
Misurare un servizio, un prompt lunghissimo aveva sulle risposte in corso
{cite}`luo2025autellix`.

Le soluzioni proposte ragionano sul programma intero e si dividono in due
famiglie. Autellix dà la precedenza al programma che fino a quel momento ha
ricevuto meno servizio; Continuum, e prima di lui InferCept per le richieste che
rientrano, rispettano l'ordine d'arrivo del programma, non quello della singola
chiamata.

Una simulazione a numeri tondi confronta tre regole su due carichi diversi. Le
regole sono l'ordine d'arrivo delle chiamate, il minor servizio ricevuto dal
programma (la regola di Autellix, chiamata PLAS) e l'ordine d'arrivo dei
programmi. Nel primo carico le lunghezze sono molto disuguali: quattro programmi
su cinque fanno quasi sempre una o due chiamate, e il programma restante ne fa
in media una ventina. Nel secondo carico tutti i programmi ne fanno sette.

Il motore ha quattro posti nel batch ed è occupato per circa l'85% del tempo. Il
tempo si misura in passi, e a ogni passo ciascun posto esegue un'unità di
lavoro. Tutte le grandezze casuali si estraggono all'arrivo di ogni programma,
in modo che le tre regole servano esattamente lo stesso carico. La simulazione
stampa il numero medio di passi che un programma impiega per completarsi,
calcolato su tutti i programmi e, nel primo carico, anche sui soli programmi
corti (al più due chiamate) e sui soli lunghi (almeno venti).

```python
import random

# Un conto a numeri tondi, non una misura. A ogni passo il motore fa avanzare
# di un'unità di lavoro fino a POSTI chiamate pronte, scelte da una regola.
# Un programma è una fila di chiamate; fra una chiamata e la successiva
# aspetta uno strumento per 1-6 passi. Tutto si sorteggia all'arrivo del
# programma, così le tre regole servono lo stesso carico.
POSTI, PASSI = 4, 60_000

def simula(chiamate, arrivi, regola, seme=0):
    rng = random.Random(seme)
    arrivo, pronto, servito, lavori, pause = {}, {}, {}, {}, {}
    tot, fatte, durata = {}, {}, {}
    prossimo, p, lavoro = rng.expovariate(arrivi), 0, 0
    for t in range(PASSI):
        while prossimo <= t:                      # arriva un programma
            n = chiamate(rng)
            arrivo[p], pronto[p], servito[p] = t, t, 0
            tot[p], fatte[p] = n, 0
            lavori[p] = [1 + int(rng.expovariate(1 / 3)) for _ in range(n)]
            pause[p] = [rng.randint(1, 6) for _ in range(n - 1)]
            p, prossimo = p + 1, prossimo + rng.expovariate(arrivi)
        chiave = {"FCFS per chiamata": lambda q: (pronto[q], q),
                  "PLAS": lambda q: (servito[q], q),
                  "FCFS per programma": lambda q: (arrivo[q], q)}[regola]
        attivi = [q for q in pronto if pronto[q] <= t]
        for q in sorted(attivi, key=chiave)[:POSTI]:
            servito[q] += 1
            lavori[q][fatte[q]] -= 1
            lavoro += 1
            if lavori[q][fatte[q]] == 0:          # la chiamata è finita
                fatte[q] += 1
                if fatte[q] == tot[q]:
                    durata[q] = t + 1 - arrivo[q]
                    del pronto[q]
                else:                             # ora lavora lo strumento
                    pronto[q] = t + 1 + pause[q][fatte[q] - 1]
    dopo = [q for q in durata if arrivo[q] > PASSI // 10]   # senza l'avvio
    media = lambda xs: sum(xs) / len(xs) if xs else 0.0
    return (lavoro / (POSTI * PASSI), media([durata[q] for q in dopo]),
            media([durata[q] for q in dopo if tot[q] <= 2]),
            media([durata[q] for q in dopo if tot[q] >= 20]))

def disuguali(rng):       # quattro programmi su cinque corti, uno lunghissimo
    m = 2 if rng.random() < 0.8 else 20
    return 1 + int(rng.expovariate(1 / (m - 1)))

def tutti_uguali(rng):    # sette chiamate per tutti
    return 7

for nome, chiamate, arrivi in [("disuguali", disuguali, 0.186),
                               ("tutti uguali", tutti_uguali, 0.138)]:
    print(nome)
    for regola in ["FCFS per chiamata", "PLAS", "FCFS per programma"]:
        uso, tutti, corti, lunghi = simula(chiamate, arrivi, regola)
        riga = f"  {regola:<19} occupato {uso:.0%}  tutti {tutti:5.1f}"
        if nome == "disuguali":
            riga += f"  corti {corti:5.1f}  lunghi {lunghi:6.1f}"
        print(riga)
```

```text
disuguali
  FCFS per chiamata   occupato 84%  tutti  47.1  corti   9.6  lunghi  361.7
  PLAS                occupato 84%  tutti  44.8  corti   5.5  lunghi  419.9
  FCFS per programma  occupato 84%  tutti  65.2  corti  37.1  lunghi  295.0
tutti uguali
  FCFS per chiamata   occupato 86%  tutti  78.6
  PLAS                occupato 86%  tutti 100.6
  FCFS per programma  occupato 86%  tutti  67.4
```

Con lunghezze così disuguali PLAS completa i programmi corti in 5,5 passi,
contro i 9,6 dell'ordine d'arrivo delle chiamate e i 37,1 dell'ordine d'arrivo
dei programmi, e abbassa anche la durata media calcolata su tutti i programmi:
44,8 passi contro 47,1 e 65,2. Lo svantaggio ricade sui programmi lunghi, che
passano da 361,7 e 295,0 a 419,9 passi. [Con sette chiamate per tutti, invece,
la stessa regola diventa la peggiore]{.pt-matita}: 100,6 passi in media contro
78,6 e 67,4.

`````{tab} Elementare

A un cliente importa quando finisce la sua cena, non quanto in fretta è arrivato
ogni singolo piatto. In sala ci sono tavolate che restano tutta la sera e
ordinano una portata dopo l'altra, e clienti di passaggio che prendono uno o due
piatti. Se il maître fa passare le comande nell'ordine in cui arrivano, la
tavolata che mangia da due ore ordina l'ottava portata un attimo prima che tu
ordini il primo dei tuoi due piatti, e tu aspetti dietro di lei. Mentre mangi,
lei ordina la nona, e quando ordini il secondo piatto aspetti di nuovo.

L'ideale sarebbe servire per primo chi ha meno portate ancora da mangiare, ma
il maître non sa quante ne ordinerà ciascuno. Sa però quanto ciascuno ha già
mangiato, e serve per primo chi ha mangiato meno. Dove quasi tutti prendono uno
o due piatti e pochi restano tutta la sera, chi ha già mangiato molto è quasi
certamente uno di quei pochi, e ne ha ancora per molto. In quel locale, quindi,
servire prima chi ha mangiato meno vuol dire quasi sempre servire prima chi ha
meno da mangiare. Nella simulazione chi prende uno o due piatti finisce in poco
più di metà del tempo che gli servirebbe con le comande servite in ordine
d'arrivo, una per una, e anche la durata media della cena di tutti si accorcia.

In un locale a menù fisso, dove tutti mangiano sette portate, la regola si
rovescia. Chi ha già mangiato molto è vicino al dolce, e farlo aspettare tiene
occupato il suo tavolo più a lungo. Lì conviene servire i clienti nell'ordine in
cui sono arrivati al ristorante, così che chi è entrato prima finisca prima e
liberi il posto.

Nel ristorante dei piatti singoli, però, la tavolata che resta tutta la sera
finisce sempre in fondo alla fila, perché arrivano di continuo clienti nuovi.
Per questo, quando il maître si accorge che la tavolata ha aspettato troppo
rispetto a quanto è stata servita, la porta in testa alla fila. Inoltre, per
non far correre il cameriere da un tavolo all'altro a ogni boccone, non stila
una classifica esatta: divide le comande in poche fasce secondo il cliente
(appena arrivato, a metà cena, di lunga sosta), dentro ciascuna fascia le serve
in ordine d'arrivo, e sposta nella fascia sotto una comanda che richiede troppo
tempo.

A volte una tavolata grande si divide in gruppetti che ordinano per conto loro,
e se ne va soltanto quando ha finito il gruppetto con più portate. In quel caso
il maître conta la fila di portate più lunga che un gruppetto abbia già
mangiato, perché è l'indizio migliore che ha di quanto la tavolata resterà
ancora, e serve tutti i gruppetti secondo quel numero, così che nessuno resti
indietro. Il maître fa tutto questo leggendo il numero del tavolo sulle
comande. Una sera, infine, una tavolata appena seduta detta l'intero menù, e le
portate partono una dopo l'altra senza che nessuno debba chiederle; ma per
farlo la tavolata deve sapere fin dall'inizio tutto quello che ordinerà.

`````

`````{tab} Superiore

L'obiettivo è il tempo medio di risposta dei programmi. Su un server solo, la
regola che serve per primo il lavoro residuo più corto (SRPT) lo minimizza, ma
richiede di conoscere il lavoro residuo, che un motore non conosce
{cite}`luo2025autellix`. Fra le regole che non usano la lunghezza del lavoro,
la regola di riferimento serve per primo il lavoro che ha ricevuto meno
servizio (*least attained service*, LAS). Si consideri una coda GI/GI/1, con
arrivi e durate indipendenti, di distribuzioni qualunque, e un server solo. Se
le lunghezze hanno tasso di guasto decrescente (il tasso di guasto è la densità
in $x$ divisa per la probabilità di superare $x$; la classe è detta DFR, e
comprende alcune delle distribuzioni a coda pesante più note), LAS rende la
lunghezza della coda stocasticamente minima, a ogni istante, fra le regole che
non conoscono il servizio residuo. Con tasso crescente (IFR) l'ordine si
rovescia, e prevalgono le regole che non interrompono il servizio, come FCFS.
Il risultato è di Righter e Shanthikumar, ed è esposto nella rassegna di Nuyens
{cite}`nuyens2004foreground`. In regime stazionario, per la legge di Little
vista in {doc}`Servire un modello </MLOps/deployment-e-serving>`, la coda
minima comporta il tempo medio minimo. L'intuizione sta nella vita residua
media, $\mathbb{E}[X - a \mid X > a]$, che per una distribuzione DFR cresce con
il servizio già ricevuto $a$.

PLAS (*program-level attained service*) applica LAS ai programmi, assegnando
alla chiamata $c_j$ la priorità

$$
p(c_j) = \sum_{i < j} d_i ,
$$

dove la somma corre sulle chiamate già completate dello stesso programma e $d_i$
è il tempo di esecuzione di $c_i$; a un valore più alto corrisponde una priorità
più bassa. Per un programma che si dirama, ATLAS (*adaptive thread-level
attained service*) usa il cammino critico, la catena più lunga di chiamate
dipendenti:

$$
p(c_j) =
\begin{cases}
0 & \text{se } c_j \text{ è una radice}, \\
\max_{c_i \in \mathcal{P}(c_j)} \bigl\{ p(c_i) + d_i \bigr\} & \text{altrimenti},
\end{cases}
$$

dove $\mathcal{P}(c_j)$ è l'insieme delle chiamate genitrici. In pratica
Autellix tiene un solo numero per programma, il cammino critico più lungo
osservato, che tutte le chiamate del programma ereditano; in questo modo i rami
avanzano insieme. Le priorità continue possono degenerare in un turno a
rotazione (un poco di servizio a ciascuna chiamata), con molti cambi di
contesto e trasferimenti di cache. Per evitarlo Autellix le discretizza in $K$
code, ciascuna associata a un intervallo di valori di $p$, con FCFS all'interno
di ogni coda e un quanto di tempo, allo scadere del quale la chiamata scende
nella coda successiva. Contro la fame (*starvation*) dei programmi lunghi, una
chiamata risale alla prima coda quando
$(w_{\text{prog}} + w_c)/(d_{\text{prog}} + d_c) \ge \beta$, dove $w$ indica le
attese e $d$ i servizi del programma e della chiamata; il parametro $\beta$
regola il compromesso fra tempo medio ed equità.

Né PLAS né la simulazione soddisfano le ipotesi del teorema. Entrambi hanno più
posti nel batch, e il programma è assente dal motore mentre lo strumento
lavora; PLAS, inoltre, misura il servizio in tempo effettivo, che dipende dalle
altre richieste presenti nel batch, e la simulazione conta nel servizio anche
la chiamata in corso. La simulazione ritrova comunque il verso del teorema. Se
il numero di chiamate è tratto da una miscela di due geometriche, il lavoro di
un programma è una miscela di geometriche, una distribuzione DFR, e PLAS
abbassa la media di tutti perché i programmi corti guadagnano più di quanto
perdano i lunghi. Con sette chiamate per tutti, il lavoro è una somma di sette
geometriche, una distribuzione IFR, e PLAS diventa la regola peggiore.
Continuum sceglie l'ordine d'arrivo del programma perché nelle sue tracce i
programmi che hanno già fatto molte chiamate hanno in media meno lavoro davanti
($\zeta > 0$). In definitiva, scegliere fra le due famiglie equivale a stimare
la forma della distribuzione delle lunghezze, e la stima va rifatta quando il
carico cambia.

Un programma può anche dichiarare la propria struttura. In Parrot i segnaposto
di ingresso e di uscita nel prompt, detti *variabili semantiche*, collegano una
chiamata all'altra. Da questi collegamenti il servizio ricava il grafo delle
dipendenze, avvia la chiamata successiva senza ripassare dal cliente, e deduce
dall'obiettivo dichiarato sull'uscita finale come servire le chiamate
intermedie {cite}`lin2024parrot`. Quando il programma si dirama (`fork`), il
frontend di SGLang invia per primo il prefisso comune, che così entra in cache
prima dei rami {cite}`zheng2024sglang`. Un grafo dichiarato, però, descrive
bene una pipeline fissa e male un agente che sceglie il passo successivo
leggendo il risultato dello strumento: è questa l'obiezione di Continuum a
Parrot.

`````

## Quale replica

Quando una replica non basta, le richieste si distribuiscono fra più copie dello
stesso modello, tante quante ne indica {doc}`Quante repliche accendere
</MLOps/capacita-e-costo>`. L'instradamento descritto in {doc}`Davanti ai
modelli </MLOps/gateway-e-affidabilita>` sceglieva fra modelli diversi. Le
repliche di uno stesso modello, invece, si distinguono per ciò che hanno in
memoria, perché ognuna conserva la propria **cache dei prefissi**, cioè la KV
cache delle parti iniziali delle richieste che ha già letto. Un bilanciatore
del carico classico non ne tiene conto: il turno a rotazione (*round robin*)
invia le richieste alle repliche in ordine ciclico, e l'altra regola comune le
invia alla replica con meno richieste in corso.

Nelle misure di Autellix, ad esempio, fra chiamate dello stesso programma la
quota di token in ingresso già presenti in cache resta sopra il 90% per ogni
lunghezza dell'ingresso. Fra programmi diversi, al contrario, la stessa quota
cala rapidamente al crescere della lunghezza, perché i programmi hanno in comune
soltanto l'istruzione di sistema, le righe che dicono al modello come
comportarsi {cite}`luo2025autellix`. Inviare la richiesta alla replica che ha in
cache il prefisso più lungo si chiama **instradamento consapevole della
cache**. In {doc}`Quando la memoria finisce </MLOps/metriche-di-servizio>`
questo criterio andava bilanciato con il carico della replica che riceve la
richiesta: senza questo contrappeso, un prefisso molto richiesto attira sulla
stessa replica tutto il traffico che lo condivide.

`````{tab} Elementare

Il ristorante ha più sale uguali, che sono le repliche, e all'ingresso un
secondo maître decide in quale sala far sedere chi arriva. In ogni sala la
tavola della casa, con il pane e la carta dei vini, è apparecchiata allo stesso
modo (è l'istruzione di sistema), e chi entra per un piatto veloce trova
quasi tutto pronto in qualunque sala. Non così la comitiva che rientra dal
telefono alla decima portata, perché la sua tavola sta in una sala sola. Se il
maître manda i clienti nelle sale a turno, o nella sala meno affollata, le sale
si riempiono in modo uniforme, ma la comitiva finisce spesso in una sala dove
non c'è niente di suo, e la sua tavola va rifatta da capo.

Il maître, allora, guarda per ogni cliente quanta parte della sua tavola è già
pronta in ciascuna sala. Una sera arriva un uomo per il menù della festa, che si
serve su una tavola lunga e lenta da preparare; nella sala verde quella tavola è
già allestita. [In
quella sala è già pronto più di metà di quello che gli serve, e lui ci
va]{.pt-matita}. Una coppia che non trova pronta più di metà della sua tavola in
nessuna sala va nella sala meno carica. Il maître riconosce la sala meno carica
dal lavoro fatto lì negli ultimi minuti, dalle tavole da sparecchiare per far
posto alla coppia (che pesano di più se molti clienti le usano) e dalla tavola
da preparare per lei. Se però in una sala quasi tutti sono a metà cena, il
cameriere di quella sala ha le mani libere, e la coppia va lì senza bisogno di
fare il calcolo.

Verso le nove arriva un pullman di clienti per il menù della festa. La sala
verde si riempie mentre le altre restano mezze vuote, e il maître se ne accorge
solo quando la fila si è già formata, perché valuta il carico sugli ultimi
minuti. Allora manda i successivi clienti della festa nella sala gialla, che per
servirli prepara anche lei la tavola lunga. Se nemmeno così la fila davanti alla
sala verde si accorcia, il maître fa allestire in anticipo la tavola della festa
in un'altra sala ancora, e divide fra le sale i clienti di quel menù. Nella sala
verde, intanto, il cameriere serve più spesso chi trova la tavola già pronta, ma
ogni tanto serve anche chi ha tutto da preparare, così nessuno resta escluso.

In un altro ristorante il maître all'ingresso segue una regola più semplice.
Chi arriva per un piatto veloce va nella sala con meno clienti; la comitiva con
la cena a metà torna sempre nella propria sala, anche quando è piena e deve
aspettare un po’ davanti alla porta, perché rifarle la tavola altrove
costerebbe di più.

`````

`````{tab} Superiore

Si consideri una richiesta con un prompt di $L$ token, e per la replica $g$
siano $L^{\text{hit}}_{g}$ i token che la richiesta trova nella cache della
replica e $L^{\text{miss}}_{g} = L - L^{\text{hit}}_{g}$ quelli da calcolare.
Preble mantiene un albero dei prefissi globale, che per ogni nodo registra quali
repliche lo hanno in cache e quante richieste lo hanno condiviso in una finestra
recente di durata $H$ (tre minuti, per impostazione predefinita). Le decisioni
seguono la regola E2, di sfruttamento ed esplorazione
{cite}`srivatsa2025preble`. Se sul prefisso più lungo trovato vale
$L^{\text{miss}} < L^{\text{hit}}$, cioè [se la parte in cache supera la metà
del prompt, la richiesta sfrutta la cache]{.pt-matita} e va alla replica che
possiede il nodo più lungo del cammino; fra più candidate, sceglie quella di
costo minimo. Altrimenti la richiesta esplora, e va alla replica che minimizza

$$
\begin{aligned}
C_g &= Q_g + E_g + R_g, \\
Q_g &= \sum_{x \in \mathcal{W}_g} \Bigl(t_{\text{pre}}\bigl(L^{\text{miss}}_{x,g}\bigr) +
t_{\text{dec}}(\bar{o}_g)\Bigr), \\
E_g &= \sum_{v \in \mathcal{E}_g} t_{\text{pre}}(\ell_v)\, \nu_v, \qquad
R_g = t_{\text{pre}}\bigl(L^{\text{miss}}_{g}\bigr),
\end{aligned}
$$

dove $\mathcal{W}_g$ è l'insieme delle richieste servite dalla replica nella
finestra, $L^{\text{miss}}_{x,g}$ il numero di token che la richiesta $x$ non vi
ha trovato in cache, $t_{\text{pre}}$ e $t_{\text{dec}}$ i tempi di prefill e di
decode, stimati con regressioni misurate in anticipo, $\bar{o}_g$ la lunghezza
media delle uscite nella finestra, $\mathcal{E}_g$ l'insieme dei nodi da
rimuovere per fare posto, $\ell_v$ la lunghezza del nodo $v$ e $\nu_v$ la quota
di richieste della finestra che lo condividono. La somma tiene conto del
carico recente della replica, del costo delle rimozioni e del prefill della
richiesta stessa. Prima di questo confronto, una richiesta da esplorare che
consiste quasi tutta di prefill va alla replica in cui il decode prevale oltre
una soglia, perché lì la capacità di calcolo è sottoutilizzata.

Dopo l'assegnazione, Preble corregge il carico. Se il carico della replica più
carica supera di un fattore fissato quello della più scarica, le richieste
future che sfrutterebbero la prima vanno alla seconda, finché il
divario non rientra. Se l'attesa media in coda per un prefisso raddoppia nella
finestra, il prefisso viene replicato e il suo sottoalbero si divide in base al
carico. All'interno della replica, poi, le richieste in attesa sono ripartite in
un numero fisso di gruppi secondo la quota di prompt che trovano in cache, e
ogni gruppo riceve una parte dei posti, tanto più grande quanto più alta è la
sua quota in cache. Servire
sempre per prima la richiesta con il prefisso in cache più lungo, come fa
l'ordinamento per affinità di prefisso di SGLang, affamerebbe infatti le altre
richieste.

Autellix usa una regola più semplice, che deriva dalla sua misura della quota in
cache. Una richiesta di al più 2.048 token, che trova comunque in cache
l'istruzione di sistema su qualunque replica (la quota di token trovati in cache
è almeno del 75%), va alla replica meno usata. Una richiesta più lunga va alla
replica del suo programma, scelta come la meno usata al momento della prima
chiamata lunga {cite}`luo2025autellix`. Si tratta di un’**affinità di
sessione** limitata alle richieste per le quali la località conta più dello
squilibrio di carico.

Le due regole falliscono in punti diversi. Poiché Preble valuta il carico su
una finestra passata, una raffica improvvisa di richieste su un prefisso molto
usato (un prefisso caldo) lo coglie in ritardo: è il caso che il
ribilanciamento e la replica dei prefissi correggono. Autellix lega le richieste
lunghe alla replica del programma qualunque sia il suo carico, e accetta in
cambio qualche attesa in coda. Non lega invece le richieste corte, perché in
quel caso i programmi grandi e paralleli finirebbero per dominare una replica.

`````

Le decisioni del motore riguardano tutte le stesse risorse, la memoria e il
calcolo della scheda, ma le misurano in unità diverse: memoria per tempo in
InferCept, tempo di completamento dei programmi in Continuum e in Autellix,
tempo di calcolo nella scelta della replica. Ciascuna, inoltre, fallisce in un
punto diverso: la durata di uno strumento che nessuno sa prevedere, la
disuguaglianza fra le lunghezze dei programmi, il prefisso che troppe richieste
vogliono sulla stessa replica.

`````{tab} Elementare

```{admonition} Da ricordare
:class: important
- Un agente ordina una cena intera, una portata dopo l'altra, e fra una portata
  e la successiva la comitiva esce a telefonare. Il maître sa che le portate
  appartengono alla stessa cena solo se sulla comanda c'è il numero del tavolo.
- Mentre la comitiva è al telefono, il tavolo si può lasciare com'è,
  sparecchiare o caricare su un carrello, e il danno si misura in sedie-minuto.
  Lasciarlo spreca posti per tutta la telefonata; sparecchiare ferma il giro
  della sala mentre si riapparecchia; il carrello lo ferma all'uscita e al
  rientro. Questo calcolo vale perché alla porta c'è la fila.
- Per le telefonate brevi conviene lasciare il tavolo, per quelle lunghe no; il
  confine si sposta a seconda di quanto è piena la sala e di quanti bicchieri
  lascia ogni portata.
- Si può anche promettere il tavolo per un numero fisso di minuti, scelto in
  base alle durate già osservate per quel tipo di telefonata e a quanto si
  risparmia, contando anche l'attesa che la comitiva farebbe al ritorno. Allo
  scadere si sparecchia comunque.
- Conviene servire prima chi ha mangiato meno, se quasi tutti prendono uno o due
  piatti e pochi restano tutta la sera, e chi è entrato prima, se tutti hanno lo
  stesso menù. Nel primo caso le tavolate lunghe restano svantaggiate, e serve
  un correttivo per chi aspetta da troppo tempo.
- Quando le sale sono più di una, mandare il cliente dove la sua tavola è già
  pronta conviene finché quella sala non si riempie troppo. Se è pronta più di
  metà della tavola il cliente va lì, altrimenti va nella sala meno carica.
```

`````

`````{tab} Superiore

```{admonition} Da ricordare
:class: important
- Un agente è un programma di chiamate dipendenti, con un contesto che cresce
  ($L_{j+1} = L_j + o_j + r_j$ finché l'harness non lo riscrive) e interruzioni
  di durata variabile. Il motore riconosce con certezza le chiamate di uno
  stesso programma solo grazie a un identificativo di sessione o di programma.
- InferCept misura lo spreco in memoria per tempo,
  $S_{\text{cons}} = t_{\text{s}} L m_{\text{kv}}$,
  $S_{\text{scar}} = \Delta(L)(L m_{\text{kv}} + M_{\text{altri}})$,
  $S_{\text{spos}} = 2 t_{\text{sw}}(L)(L m_{\text{kv}} + M_{\text{altri}})$,
  supponendo la memoria contesa (senza coda, conservare non costa nulla). In
  regime saturo la soglia di conservazione cresce con il carico e dipende da
  $m_{\text{kv}}$. Per gli strumenti non profilati InferCept stima la durata con
  il tempo trascorso, esegue il ricalcolo a pezzi nella capacità libera,
  trasferisce la cache in pipeline e sceglie la strada richiesta per richiesta
  {cite}`abhyankar2024infercept`.
- Continuum fissa la cache per un tempo di vita
  $T^* = \arg\max_T F_f(T)(t_{\text{rip}} + \zeta \bar{w}) - T$, che conta nel
  beneficio anche l'attesa al rientro e limita la perdita quando la durata dello
  strumento smentisce le previsioni; il costo $uT$ è una stima prudente
  {cite}`li2025continuum`.
- PLAS dà la precedenza al programma che ha ricevuto meno servizio, ATLAS a
  quello con il cammino critico già servito più corto, entrambi con code
  discrete e un correttivo contro la fame {cite}`luo2025autellix`. Su un server
  solo, fra le regole che non conoscono il lavoro residuo, LAS rende minimi la
  coda e il tempo medio quando le lunghezze sono DFR; con lunghezze IFR
  prevalgono, nella stessa classe, le regole che non interrompono il servizio
  {cite}`nuyens2004foreground`. PLAS non soddisfa quelle ipotesi, ma la
  simulazione ritrova il verso del risultato.
- Fra più repliche, la regola E2 sfrutta la cache se i token trovati superano
  quelli mancanti; altrimenti esplora, minimizzando la somma di carico recente,
  rimozioni e prefill. Il ribilanciamento e la replica dei prefissi caldi
  correggono gli squilibri {cite}`srivatsa2025preble`.
```

`````

Ogni decisione del motore ha un costo in secondi di scheda: la memoria tenuta
ferma, i prefill ripetuti, i trasferimenti fra scheda e host, le copie di un
prefisso troppo richiesto su più repliche. Quei secondi consumano energia, e il
{doc}`conto in energia </MLOps/energia-e-impronta>` li segue fino alla corrente
elettrica che li alimenta e all'anidride carbonica che ne deriva.
