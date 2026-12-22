---
titolo_ricerca: "TTFT, TPOT e goodput: misurare un LLM in servizio"
descrizione: "Come si misura il servizio di un modello di linguaggio: latenza
  scomposta, prefill e decode, goodput, percentili, riuso del prefisso e
  memoria."
---
# Misurare la generazione: TTFT, TPOT e goodput

Se la risposta arriva entro 0,1 secondi sembra istantanea; entro 1 secondo il
filo del pensiero non si interrompe; oltre 10 secondi l'attenzione si sposta su
altro. Sono le tre soglie che Jakob Nielsen ha reso celebri nel suo *Usability
Engineering*. Nielsen le ha ricavate dal catalogo che Robert B. Miller,
ricercatore dell'IBM di Poughkeepsie, aveva compilato venticinque anni prima,
nel 1968, in un articolo intitolato *Response Time in Man-Computer
Conversational Transactions*: un elenco dei tempi di risposta che una persona
tollera quando dialoga con una macchina. Quei numeri valgono ancora dopo più di
mezzo secolo, perché riguardano la persona che aspetta e non il computer che
risponde.

Le soglie di Miller, però, poggiano su un presupposto implicito, che con i
modelli generativi cade: che la risposta arrivi tutta insieme, nell'istante in
cui la macchina consegna il risultato. Per un classificatore è ancora così, e la
latenza è un numero solo, il tempo che passa fra la domanda e la risposta; nella
sezione {doc}`Servire un modello </MLOps/deployment-e-serving>` abbiamo visto
che la promessa su quel numero si scrive sui suoi percentili.

Un modello che genera testo, invece, non consegna la risposta in un istante: la
consegna un pezzo alla volta, per alcuni secondi, e chi la riceve comincia a
leggerla mentre arriva. Alla domanda «quanto ci mette?» non corrisponde più una
risposta sola. Ne risentono tutte le tecniche descritte in
{doc}`LLMOps </MLOps/llmops>` (il continuous batching, la PagedAttention, lo
speculative decoding, la quantizzazione dei pesi), perché, se le si misura con
il criterio sbagliato, se ne giudica male l'effetto. Per questo, prima di
usarle per ottimizzare un sistema, bisogna stabilire che cosa voglia dire, per
un servizio di questo tipo, *andare veloce*.

## Scomporre la latenza

La generazione si svolge in due fasi molto diverse fra loro, le stesse
incontrate nella sezione sui
{doc}`grandi modelli linguistici </Transformers/llm>` a proposito della KV
cache.

Nella prima fase il modello legge il prompt, tutti i token insieme, e per
ciascun token calcola e conserva le chiavi e i valori che l'attenzione rileggerà
a ogni passo successivo: l'insieme di queste chiavi e di questi valori è la KV
cache. Questa fase si chiama **prefill**.

Nella seconda fase il modello scrive la risposta un token alla volta (un token è
un pezzo di parola), e sceglie ogni token tenendo conto di tutti quelli già
scritti. È la fase di **decode**, o decodifica, ed è la più lenta: la maggior
parte del tempo serve a rileggere i pesi (i miliardi di numeri che costituiscono
il modello) più che a calcolare.

A ciascuna fase corrisponde una misura. Il **TTFT** (*time to first token*) è
il tempo che il cliente aspetta fra l'invio della richiesta e l'arrivo del
primo token, e dipende dal prefill, dall'eventuale fila di richieste davanti al
modello e dai tempi della rete. Il **TPOT** (*time per output token*) è il
tempo medio che passa fra due token successivi della stessa risposta, e dipende
dal decode.

`````{tab} Elementare

In un menù degustazione ci sono due attese, e ciascuna ti spazientisce a modo
suo. La prima è quella della prima portata: sei seduto davanti a un tavolo vuoto
e non succede niente. La seconda è l'intervallo fra una portata e la
successiva: se le portate arrivano a un ritmo regolare la serata scorre, se fra
l'una e l'altra passano venti minuti ti innervosisci, anche quando la cena, in
tutto, dura quanto una cena servita a ritmo regolare.

Nella generazione di testo succede lo stesso. La prima attesa si chiama TTFT, ed
è il tempo che passa da quando premi invio a quando compare la prima parola,
compresa l'eventuale attesa in fila. La seconda si chiama TPOT, ed è la pausa
media fra una parola e la successiva.

Il TPOT è una media, e una media descrive bene un ritmo regolare. Se però in
mezzo a duecento pause da 20 millisecondi ne capita una da due secondi, la media
sale a 30 millisecondi e sembra ancora un ritmo comodo, mentre tu hai visto il
testo fermarsi a metà di una frase. Per questo, accanto al TPOT, si controlla
sempre anche la pausa più lunga della risposta, che è quella che il lettore
ricorda.

Proviamo con dei numeri, ricordando che un token è un pezzo di parola.
Supponiamo un TTFT di 350 millisecondi, un TPOT di 25 millisecondi e una
risposta lunga 200 token, cioè un centinaio di parole. Il primo token arriva
dopo 0,350 secondi; poi ne mancano 199, uno ogni 0,025 secondi, per altri 4,975
secondi. La risposta completa arriva quindi dopo 5,325
secondi. Mentre arriva, il testo scorre sotto i tuoi occhi a una velocità pari a
uno diviso 0,025 secondi, cioè a 40 token al secondo (il passaggio che si
dimentica più spesso è riscrivere i 25 millisecondi in secondi). Se invece
dividi i 200 token per i 5,325 secondi ottieni 37,6 token al secondo: è un terzo
numero, che distribuisce l'attesa iniziale su tutta la risposta e non
corrisponde a nessun momento della cena.

`````

`````{tab} Superiore

Siano $\text{TTFT}$ il tempo che intercorre fra l'invio della richiesta da parte
del cliente e la ricezione del primo token, $\text{TPOT}$ il tempo medio fra due
token consecutivi della stessa risposta e $N_{\text{out}}$ il numero di token
generati. In funzione di queste grandezze la latenza totale è

$$
T = \text{TTFT} + (N_{\text{out}} - 1)\cdot \text{TPOT},
$$

dove $N_{\text{out}} - 1$ è il numero degli intervalli fra token, che sono uno
in meno dei token. Invertendo la relazione si ottiene la definizione con cui il
TPOT si misura, $\text{TPOT} = (T - \text{TTFT}) / (N_{\text{out}} - 1)$. Per un
testo letto mentre arriva, la grandezza che l'utente percepisce è la **velocità
di scorrimento** $1/\text{TPOT}$, espressa in token al secondo, più che la
durata $T$.

Il server osserva solo una parte del TTFT, quella che va dalla ricezione della
richiesta all'emissione del primo token, cioè la fila e il prefill. Questa parte
si chiama TTFT lato server, ed è la sola che una replica può misurare da sé; il
resto del TTFT è dovuto alla rete e ai passaggi intermedi fra il cliente e la
replica, che {doc}`Davanti ai modelli </MLOps/gateway-e-affidabilita>` scompone
tratto per tratto.

Con $\text{TTFT} = 0{,}350$ s, $\text{TPOT} = 0{,}025$ s e
$N_{\text{out}} = 200$ si ottiene $T = 0{,}350 + 199 \times 0{,}025 = 5{,}325$
s, con una velocità di scorrimento di $1/0{,}025 = 40$ token/s. Il rapporto
$N_{\text{out}}/T = 200/5{,}325 \approx 37{,}6$ token/s è invece il throughput
medio della *richiesta*: comprende l'attesa iniziale, e quindi non descrive
nessun istante dell'esperienza.

Il TPOT, però, è una media, mentre l'utente percepisce uno per uno gli
intervalli fra un token e il successivo, cioè l’**ITL** (*inter-token
latency*), e il TPOT coincide con ciascun intervallo solo se il flusso è
regolare. Un singolo intervallo da due secondi in mezzo a duecento da 20
millisecondi sposta il TPOT di appena dieci millisecondi, ma rovina la
risposta: per questo si sorveglia anche l'ITL massima di ogni richiesta. Con lo
speculative decoding la media inganna in un altro modo. I token arrivano a
raffiche, più d'uno per passo, e la distribuzione dell'ITL si divide in due
gruppi: intervalli quasi nulli dentro una raffica e un passo intero fra una
raffica e la successiva. Il TPOT medio fonde i due gruppi in un valore che non
si presenta mai.

`````

Per vedere che le due misure non sono intercambiabili basta distribuire la
stessa attesa totale in due modi diversi. Un primo sistema, con TTFT di 0,350 s
e TPOT di 25 ms, impiega 5,325 secondi per generare 200 token; un secondo
sistema, con TTFT di 2,340 s e TPOT di 15 ms, impiega
$2{,}340 + 199 \times 0{,}015 = 5{,}325$ secondi, lo stesso tempo al millesimo.
Il primo, tuttavia, comincia a scrivere quasi subito e fa scorrere il testo a 40
token al secondo; il secondo lascia lo schermo vuoto per oltre due secondi e poi
emette il testo a $1/0{,}015 \approx 67$ token al secondo. Misurati con un
numero solo, i due sistemi sarebbero indistinguibili.

Il secondo sistema offre per di più una velocità che chi legge non può
sfruttare. Per capire perché, bisogna sapere a quante parole corrisponde un
token. Il tokenizzatore del modello spezza le parole lunghe in due o tre pezzi,
per cui un capoverso in italiano richiede fra uno e mezzo e due e mezzo token
per parola, a seconda dei testi su cui il tokenizzatore ha imparato a
dividerle. Un lettore adulto legge tre o quattro parole al secondo, e quindi
consuma all'incirca 4,5-10 token al secondo. Un sistema che ne consegna 40 è
dunque da quattro a nove volte più veloce di chi legge, e un'ulteriore
accelerazione non si nota: le parole erano già sullo schermo prima che l'occhio
le raggiungesse.

Il TTFT, invece, resta percepibile, perché è un tempo in cui sullo schermo non
succede niente, e le soglie di Nielsen dicono quanto pesa: soltanto sotto il
decimo di secondo l'attesa passa inosservata, mentre oltre il secondo il filo
del pensiero comincia a interrompersi. Ne discende un criterio di progetto:
[sotto una certa soglia il TPOT smette di essere percepibile, mentre il TTFT
continua a esserlo finché resta sopra il decimo di secondo]{.pt-matita}.

Il criterio vale per un testo che una persona legge mentre arriva. Quando la
risposta serve solo completa, conta la durata totale, e il TPOT torna a
pesare per intero. Succede quando a leggere la risposta è un programma, come un
agente che aspetta l'uscita per decidere il passo successivo; quando la risposta
è un JSON, che si può usare solo completo; quando la precedono token di
ragionamento che nessuno vede. Su una risposta di 2.000 token, dieci
millisecondi in meno per token fanno venti secondi in meno.

## Prefill e decode sono due mestieri diversi

Le due metriche misurano due fasi che impegnano la GPU in modo opposto: il
prefill è limitato dalla capacità di calcolo, il decode dalla banda della
memoria. Da questa differenza discendono i due rimedi di scheduling, il chunked
prefill e la disaggregazione.

`````{tab} Elementare

Una fotocopiatrice industriale, prima di stampare anche una sola pagina, deve
scaldarsi per un minuto. Se devi copiare duemila pagine, quel minuto si
distribuisce su duemila fogli e non te ne accorgi; se devi copiarne una sola,
aspetti un minuto per un foglio, e la macchina passa quasi tutto il tempo a
scaldarsi.

Il prefill somiglia al primo caso. Il modello legge in una volta sola tutte le
parole del prompt, e il riscaldamento, che qui consiste nel portare i miliardi
di numeri del modello dalla memoria ai circuiti di calcolo, è compensato da
molto lavoro utile. Un prompt lungo il doppio richiede all'incirca il doppio del
tempo, e quindi l'attesa della prima parola cresce con la lunghezza del testo
che hai scritto.

Il decode somiglia al secondo caso: per scrivere una parola sola bisogna
rileggere tutto il modello, e intanto i circuiti di calcolo restano quasi fermi
ad aspettare. L'unico modo di sfruttare meglio il riscaldamento è raccogliere le
pagine di sessantaquattro clienti diversi e stamparle tutte insieme, una per
ciascuno: così il minuto si divide per sessantaquattro. È il batch: l'insieme
delle richieste che il servizio fa avanzare in una sola passata.

[I due lavori non convivono bene sulla stessa macchina nello stesso
momento]{.pt-matita}. Se, mentre venti persone ricevono la risposta parola per
parola, arriva qualcuno con un prompt lunghissimo, la fotocopiatrice si dedica a
lui, e gli altri vedono il loro testo bloccarsi a metà frase, come in un
singhiozzo.

`````

`````{tab} Superiore

Riprendiamo l’intensità aritmetica del modello roofline, introdotta nella
{doc}`sezione sulla memoria della GPU </GPU/gerarchia-memoria>`: il numero di
FLOP eseguiti per ogni byte letto dalla memoria. Per un modello da $N_p$
parametri il costo di una passata in avanti è di circa $2 N_p$ FLOP per token
elaborato, mentre i pesi, in 16 bit, occupano $2 N_p$ byte e si leggono una
volta sola per passata. Se una passata elabora $n_{\text{tok}}$ token insieme,
si ha

$$
I \approx \frac{2 N_p \, n_{\text{tok}}}{2 N_p} = n_{\text{tok}}
\quad \text{FLOP/byte},
$$

dove $I$ è l'intensità aritmetica e $n_{\text{tok}}$ il numero di token
elaborati nella stessa passata; si trascurano la KV cache e l'attenzione, che
spostano i valori ma non la conclusione. Si noti che $n_{\text{tok}}$ conta i
*token* e non le richieste: è la stessa grandezza in prefill e in decode, ma in
prefill la forniscono i token di un prompt, in decode le sequenze del batch, un
token ciascuna. Le due fasi cadono così ai due
lati del ginocchio del roofline, che sulle schede da datacenter si trova fra un
centinaio e qualche centinaio di FLOP/byte:

- prefill: un prompt di 2.048 token dà $I \approx 2048$ FLOP/byte, ben oltre
  il ginocchio. La fase è compute-bound, e il suo tempo cresce all'incirca
  linearmente con la lunghezza del prompt, finché il termine quadratico
  dell'attenzione resta minoritario rispetto a quello lineare degli strati
  densi; per questo il TTFT dipende soprattutto dalla lunghezza del prompt.
- decode: una sequenza sola dà $I \approx 1$ FLOP/byte, e la fase è
  profondamente memory-bound, come mostra {doc}`LLMOps </MLOps/llmops>`. Il
  batching serve a spostare $I$ verso destra: 64 sequenze elaborate insieme, un
  token ciascuna, portano l'intensità a circa 64 FLOP/byte.

Quando le due fasi condividono la GPU nella stessa iterazione dello scheduler,
[l'operazione lunga blocca quelle brevi]{.pt-matita}. Un prefill da 8.000 token
può occupare la scheda per centinaia di millisecondi, e ogni sequenza in decode
attende per tutto quel tempo prima di produrre il token successivo. È il
classico **head-of-line blocking**, il blocco in testa alla fila: la coda della
distribuzione dell'ITL si allunga e la p99 del TPOT peggiora, mentre la media
resta accettabile {cite}`agrawal2024taming`.

Dalle due intensità si ricavano anche dei limiti inferiori per i tempi. Un
prefill di $L$ token non può durare meno del tempo richiesto dal suo calcolo, e
un passo di decode con $b$ sequenze, ciascuna con un contesto di
$n_{\text{ctx}}$ token, non può durare meno della lettura dei pesi e della
cache:

$$
t_{\text{prefill}} \gtrsim \frac{2 N_p L}{\eta\, P_{\text{picco}}}, \qquad
t_{\text{passo}} \gtrsim \frac{M_w + b\, n_{\text{ctx}}\, m_{\text{kv}}}{B_{\text{picco}}},
$$

dove $P_{\text{picco}}$ è il picco di calcolo della scheda, $\eta$ la frazione
di quel picco che si riesce a ottenere, $M_w = 2N_p$ i byte dei pesi,
$m_{\text{kv}}$ i byte di KV cache per token e $B_{\text{picco}}$ la banda
della memoria; il secondo limite, se ogni passo produce un token per sequenza,
è anche un limite inferiore del TPOT. Con $N_p = 7\cdot10^9$, $P_{\text{picco}}
= 10^{15}$ FLOP/s, $\eta = 0{,}5$ e $B_{\text{picco}} = 3$ TB/s, un prompt di
2.048 token richiede circa $2\cdot 7\cdot10^9 \cdot 2048 / (0{,}5\cdot10^{15})
\approx 57$ ms di prefill (con $\eta = 1$ il limite inferiore vero è la metà,
29 ms), mentre per un passo di decode di una sequenza sola, contando i soli
pesi, il limite è di $14\cdot10^9 / (3\cdot10^{12}) \approx 4{,}7$ ms. L'MBU,
di cui tratta {doc}`Quante repliche accendere </MLOps/capacita-e-costo>`,
indica quanto il TPOT misurato resti lontano da questo limite.

`````

Per evitare che le due fasi si ostacolino si sono affermati due rimedi, che
affrontano lo stesso problema in modo opposto: il primo fa convivere meglio le
due fasi, il secondo le separa.

`````{tab} Elementare

Il primo rimedio è quello della cassa del supermercato. Se arriva un cliente con
il carrello pieno, la cassiera non passa tutta la sua spesa di seguito,
lasciando in attesa chi ha in mano solo il pane: passa una decina di articoli,
poi serve chi ha il pane, poi altri dieci articoli, e così via. Il cliente con
il carrello finisce un po’ più tardi, ma nessuno resta fermo a lungo. Applicato
ai modelli, questo rimedio si chiama **chunked prefill**: il prompt lungo viene
diviso in pezzi, e fra un pezzo e l'altro si inseriscono i passi di generazione
di tutte le altre richieste.

Resta da decidere quanti articoli passare per volta, e i gruppi grandi e quelli
piccoli hanno ciascuno un difetto. Con cinquanta articoli alla volta il cliente
con il carrello se ne va presto, ma chi ha in mano il pane aspetta di più. Con
tre articoli alla volta la fila scorre per tutti, ma a ogni ripresa la cassiera
deve ritrovare nel carrello il punto in cui era rimasta, e a forza di
ricominciare impiega più tempo che a passare la spesa di seguito.

Il secondo rimedio divide il lavoro fra due reparti separati. Un gruppo di
macchine legge solo i prompt, un altro genera solo le risposte, e ciascun gruppo
è organizzato per il proprio lavoro. Questo rimedio si chiama
**disaggregazione**. Gli appunti presi durante la lettura (la KV cache) vanno
trasferiti dal primo reparto al secondo, e il trasferimento richiede tempo e
collegamenti veloci. Serve poi abbastanza lavoro da tenere occupati tutti e due
i reparti: se in tutta la giornata passano tre clienti, restano mezzi vuoti, e
sarebbe bastata una cassa sola.

`````

`````{tab} Superiore

Il **chunked prefill** {cite}`agrawal2024taming` assegna a ogni iterazione un
budget di token, e lo riempie prima con il decode e poi con pezzi di prefill.
Un prefill lungo $L$ token è diviso in $\lceil L/c \rceil$ pezzi di dimensione
$c$, e a ogni iterazione lo scheduler compone un batch con un pezzo di prefill
e tutte le sequenze in decode pronte. L'idea nasce in Sarathi, che affianca ai
*chunked prefill* delle decodifiche «a rimorchio» (*piggybacked*);
Sarathi-Serve chiama *stall-free batching* lo scheduling che ne risulta, con il
quale le generazioni in corso non vengono mai sospese per far posto a un
prefill intero. Il vantaggio è duplice: il decode non si ferma mai per più del
tempo di un pezzo, e il pezzo di prefill riempie di lavoro compute-bound
un'iterazione che altrimenti sarebbe stata memory-bound.

La scelta del parametro $c$ è un compromesso esplicito fra le due metriche. Con
$c$ grande il prefill finisce prima (TTFT più basso), ma si allunga lo stallo
dei decode (TPOT peggiore); con $c$ piccolo vale il contrario, e in più il pezzo
$k$-esimo deve rileggere la KV cache dei pezzi $1, \dots, k-1$, per cui una
suddivisione troppo fine fa ricomparire il traffico di memoria che il prefill
evitava. Per dare un ordine di grandezza, 8.000 token in pezzi da 512 danno
$\lceil 8000/512 \rceil = 16$ iterazioni, e uno stallo massimo che dura quanto
un pezzo invece che quanto l'intero prompt, cioè quasi sedici volte meno.

La **disaggregazione** {cite}`zhong2024distserve` segue la strada opposta:
assegna prefill e decode a istanze distinte, ciascuna dimensionata e
parallelizzata in base al proprio collo di bottiglia (al prefill servono
calcolo e batch di token, al decode banda e batch di sequenze). In questo modo
nessuna delle due fasi interferisce con l'altra, e i due obiettivi di servizio
si regolano in modo indipendente. Lo svantaggio è il trasferimento della KV
cache fra i due nodi, proporzionale alla lunghezza del prompt: su
interconnessioni veloci (NVLink, InfiniBand) resta una frazione del tempo di
prefill, su reti lente diventa il nuovo collo di bottiglia. Servono inoltre
abbastanza richieste da tenere occupati due gruppi di GPU, perché sotto una
certa scala due gruppi sottoutilizzati costano più di un gruppo solo,
pienamente occupato.

`````

## Il goodput, ovvero contare solo ciò che è servito bene

Con queste misure si può spiegare perché il throughput, da solo, inganna: conta
le richieste servite in un secondo, ma non dice *come* sono state servite. La
misura che corregge questo difetto prende il nome dalle reti di computer, dove
il **goodput** è la parte del traffico che arriva a destinazione ed è utile a
chi la riceve, al netto delle intestazioni e delle ritrasmissioni. Qui il
termine si estende alle richieste servite entro le soglie dichiarate.

`````{tab} Elementare

Un ristorante sistema duecento coperti a sera, ma metà dei clienti aspetta
quaranta minuti il primo piatto e se ne va prima del dolce. Quel ristorante, in
realtà, non serve duecento coperti: ne serve bene cento e ne scontenta
altrettanti. Se il proprietario guarda soltanto il numero dei coperti, i numeri
sembrano dargli ragione, e lui continuerà a riempire la sala.

Il throughput corrisponde al numero dei coperti: conta quante richieste il
sistema ha servito in un secondo. Il goodput corrisponde al numero dei clienti
serviti *bene*: si contano solo le richieste che hanno rispettato le promesse
fatte, per esempio «il primo token entro mezzo secondo, e i successivi a non più
di 50 millisecondi l'uno dall'altro». Il calcolo si riduce a una
moltiplicazione: si prendono le richieste servite in un secondo e se ne tiene la
frazione che ha rispettato entrambe le promesse. Se servi venti richieste al
secondo e solo l’$85\%$ rispetta le promesse, il goodput è
$20 \times 0{,}85 = 17$: ne hai servite venti, e ne hai soddisfatte
diciassette.

C'è però un cliente che risulta soddisfatto sulla carta senza esserlo: quello a
cui le portate arrivano tutte puntuali tranne una, che tarda mezz'ora. La sua
pausa media resta buona, e il registro lo conta fra i clienti soddisfatti,
mentre lui di quella sera ricorda solo la mezz'ora. Per questo, quando conta la
regolarità del servizio, la promessa riguarda la pausa più lunga invece di
quella media.

La differenza fra throughput e goodput si nota appena si allarga il batch. Un
batch più grande fa quasi sempre salire il throughput, perché a ogni passo la
GPU lavora per più clienti insieme; ma un passo con più clienti dura di più, e
ciascun cliente lo aspetta per intero prima di ricevere la parola successiva.
Se la fila si allunga, un batch grande la smaltisce, e conviene a tutti. Quando
invece il servizio smaltisce già le richieste man mano che arrivano, un batch
più grande, da solo, non fa servire più clienti al secondo: lo si riempie
soltanto accettandone altri. Così però si allunga l'attesa di ciascuno, finché
le promesse cominciano a non essere rispettate. Il throughput allora sale
mentre il goodput crolla: si servono più persone, e se ne soddisfano meno.

`````

`````{tab} Superiore

Siano $\tau_{\text{f}}$ e $\tau_{\text{p}}$ le soglie dichiarate per TTFT e
TPOT, e $R$ il numero di richieste completate in una finestra di durata
$\Delta t$. Il goodput è definito come

$$
G = \frac{1}{\Delta t}\sum_{i=1}^{R}
\mathbb{1}\!\left[\text{TTFT}_i \le \tau_{\text{f}}
\ \wedge\ \text{TPOT}_i \le \tau_{\text{p}}\right],
$$

dove $\mathbb{1}[\cdot]$ vale $1$ se la richiesta $i$ rispetta entrambe le
soglie e $0$ altrimenti. Costruito così, però, il goodput eredita il difetto del
TPOT, che è una media. Una richiesta con duecento intervalli da 20 ms e uno da
due secondi ha $\text{TPOT} = 29{,}85$ ms: rispetta quindi una soglia
$\tau_{\text{p}} = 50$ ms e viene contata fra quelle servite bene, benché
l'utente l'abbia vista bloccarsi a metà frase. Se nella stessa definizione si
sostituisce $\text{TPOT}_i$ con $\max_j \text{ITL}_{i,j}$, la pausa più lunga
della richiesta $i$, si ottiene un goodput più severo e più aderente
all'esperienza, che si sorveglia quando la fluidità conta.

Il throughput è la stessa somma senza l'indicatore, $R/\Delta t$. Il goodput è
dunque il throughput moltiplicato per la frazione di richieste conformi, e non
può mai superarlo. Nella pianificazione della capacità se ne usa la variante
duale, quella con cui il termine si è diffuso nella letteratura sul serving
degli LLM {cite}`zhong2024distserve`: il massimo tasso di richieste al secondo
per GPU che mantiene la conformità sopra una quota fissata (per esempio il
$90\%$). In questa forma il goodput è la metrica su cui si dimensiona il
servizio, perché lega il costo (le GPU) alla promessa (le soglie).

Restano due avvertenze. La prima è che il goodput dipende dalle soglie: non è
quindi confrontabile fra sistemi che ne dichiarano di diverse, e serve come
indicatore interno più che come dato da esibire in un comunicato. La seconda è
che il throughput misurato in token al secondo inganna più di quello misurato in
richieste al secondo, perché somma i token di prefill a quelli di decode: un
carico di prompt lunghi e risposte corte produce un numero spettacolare senza
che nessun utente veda il testo scorrere più in fretta.

`````

Confrontiamo, ad esempio, due configurazioni dello stesso sistema, con le
promesse fissate a 500 ms per il TTFT e a 50 ms per il TPOT.

La prima configurazione lavora con batch da 16 richieste: ne serve 20,0 al
secondo e ne mantiene il 92,5% entro entrambe le promesse, per cui il goodput è
$20{,}0 \times 0{,}925 = 18{,}5$. La seconda allarga il batch a 64: le richieste
servite salgono a 32,0 al secondo, il $60\%$ in più, ma la quota di quelle che
rispettano le promesse crolla al 49,4%, e il goodput scende a
$32{,}0 \times 0{,}494 = 15{,}8$, quasi il $15\%$ in meno di prima. Il
throughput, che è il numero che si guarda per abitudine, indica come migliore la
seconda configurazione; [il goodput indica il contrario, ed è il goodput ad
avere ragione]{.pt-matita}.

Le due configurazioni sono simulate e non misurate su un sistema reale: servono
a mostrare *che* throughput e goodput possono muoversi in direzioni opposte,
non a stabilire di quanto si muovano su un modello particolare. Nella
simulazione, per giunta, allargare il batch peggiora della stessa quantità
l'attesa di tutte le richieste, mentre in un sistema reale l'effetto cambia da
una richiesta all'altra, secondo la fila che ciascuna trova.

Per ogni richiesta si misura anche una grandezza che non è un tempo: il numero
di token che la richiesta consuma, considerato come una spesa.

```{figure} ../figures/costo-per-forma-di-richiesta.svg
:name: fig-costo-per-caso-uso
:alt: "Quattro barre orizzontali in scala logaritmica che confrontano quanti token consuma un'operazione a seconda della forma della richiesta: una quarantina per classificare una frase, circa quattromilatrecento per una domanda su documenti allegati, circa novemila per una conversazione di otto turni, circa sessantatremila per un report tratto da un dossier lungo. Le tacche verticali segnano cento, mille, diecimila e centomila token."
:width: 96%

Lo stesso modello consuma quantità di token molto diverse a seconda della forma
della richiesta, e la riga da osservare è quella della conversazione. Un
modello non ricorda nulla fra un turno e l'altro: per farlo rispondere gli si
rimanda ogni volta l'intera conversazione precedente. Se ogni turno aggiunge
250 token in tutto (la domanda più la risposta), il modello ne elabora, fra
letti e scritti, 250 al primo turno, 500 al secondo, 750 al terzo, e all'ottavo
ne ha elaborati in tutto $250 \times (1 + 2 + \dots + 8) = 9.000$. È il caso
peggiore, quello in cui il modello rilegge tutto da capo a ogni turno, e il
riuso del prefisso permette di evitarlo. La scala è logaritmica, e ogni tacca
in più moltiplica per dieci invece di aggiungere soltanto un po’: è l'unico
modo di far stare quaranta e sessantatremila nello stesso disegno.
```

Il divario mostrato in {numref}`fig-costo-per-caso-uso` riguarda i token, non i
prezzi dei listini: il costo dipende da quanti token servono, cioè da quanto
testo entra e quanto ne esce, e quindi dalla forma della richiesta. Per
classificare una frase, ad esempio, si inviano poche parole e se ne riceve una;
per riassumere un documento lungo se ne inviano migliaia; in una conversazione
si rinviano tutte a ogni turno. I token che si pagano a ogni turno sono gli
stessi che in quel turno occupano la finestra di contesto del modello,
riempiono la KV cache e allungano l'attesa: chi riesce a risparmiarne uno
risparmia insieme denaro, memoria e tempo.

## Le medie mentono, e qui in tre modi

Abbiamo incontrato i percentili in
{doc}`Servire un modello </MLOps/deployment-e-serving>`: la p95 è il tempo entro
cui viene servito il 95% delle richieste, la p99 quello entro cui ne viene
servito il 99%, e la promessa si scrive sui percentili, non sulla media. La
parola «coda» indica la coda della distribuzione (*tail*), formata dalle
richieste che superano un percentile alto: sono poche, molto più lente delle
altre, e sono quelle che fanno arrabbiare le persone. La coda non va confusa con
la fila d'attesa davanti al server (*queue*), che nell'italiano comune si chiama
anch'essa coda e che qui si chiama sempre fila.

Per un modello che genera testo la regola dei percentili conta ancora di più,
per tre ragioni.

La prima ragione è che i percentili vanno riportati separatamente per ciascuna
delle due attese, e non per la latenza totale. La coda del TTFT e quella del
TPOT, infatti, si allungano per cause diverse: la prima per i prompt lunghi e
per la fila all'ingresso, la seconda per i batch troppo grandi e per i prefill
che si inseriscono fra un token e l'altro. Un numero solo mescola le due cause,
e non indica a nessuno dove intervenire.

La seconda ragione è che, quando una risposta è composta di più parti, le code
delle parti si combinano fra loro, e il modo in cui si combinano dipende da
come è fatto il sistema. Il caso più insidioso è quello in cui una risposta
attende molte chiamate lanciate tutte insieme: venti frammenti di documento da
recuperare in venti archivi diversi, oppure venti programmi esterni, a ciascuno
dei quali il modello chiede un'informazione (l'ora, un tasso di cambio, una
tariffa) prima di poter rispondere. In questo caso non si attende la chiamata
media: [si attende la più lenta di tutte, e una sola chiamata finita nella coda
trascina con sé l'intera risposta]{.pt-matita}.

Supponiamo che ciascuna chiamata abbia l’$1\%$ di probabilità di essere lenta,
e che le venti chiamate siano lente per ragioni indipendenti. La probabilità
che almeno una sia lenta si ricava passando per l'evento contrario: si calcola
la probabilità che vadano bene tutte e venti, pari al prodotto di venti fattori
uguali a $0{,}99$, circa l’$82\%$, e la si sottrae da uno, ottenendo $1 -
0{,}99^{20} \approx 18\%$. La stima è per giunta ottimistica, perché
quell’$1\%$ è misurato su una chiamata sola, mentre venti chiamate che gravano
insieme sulla stessa scheda o sulla stessa rete si rallentano a vicenda, e la
probabilità di partenza aumenta. Una p99 rassicurante sul singolo passo diventa
così quasi un'interazione lenta su cinque, come argomentano Dean e Barroso
{cite}`dean2013tail`.

Lo stesso calcolo, rovesciato, serve a chi progetta il sistema. Perché venti
chiamate parallele e indipendenti restino tutte sotto la soglia 99 volte su
cento, ciascuna deve restarci con probabilità $0{,}99^{1/20} \approx 0{,}9995$:
la soglia della singola chiamata va quindi fissata sulla sua p99,95, e non sulla
p99. Dean e Barroso propongono anche un rimedio, le richieste di copertura
(*hedged requests*): se una chiamata non ha risposto entro il tempo in cui di
solito risponde il 95% delle chiamate, se ne invia una copia a un'altra replica
e si tiene la prima risposta che arriva. Con questo accorgimento la coda si
accorcia molto, e il carico aggiuntivo resta attorno al 5%.

Quando le chiamate sono in sequenza l'effetto si rovescia, e il calcolo delle
chiamate parallele non vale più. Un agente che esegue venti chiamate una dopo
l'altra non attende la più lenta, ma la somma di tutte, e nella somma un ritardo
isolato si diluisce. Venti passi da un secondo fanno venti secondi; se uno va
male e ne impiega tre, il totale diventa ventidue secondi, cioè il $10\%$ in
più, e non il $200\%$ in più subìto da quel singolo passo. In una catena di
chiamate, quindi, il rischio di superare la promessa viene dal totale, che già
di per sé è venti volte più grande di un passo solo.

La terza ragione si vede nelle due configurazioni già confrontate. Con batch da
64 il TTFT medio è 457 ms, entro l'obiettivo di 500 ms: a giudicare dalla media,
la promessa è mantenuta. La p95, però, è 729 ms, ben oltre l'obiettivo. La
simulazione conta anche le richieste che superano il mezzo secondo: con batch da
64 sono il 33,4%, una su tre, contro il $3{,}5\%$ dei batch da 16. Chi
riportasse la media lo farebbe in buona fede, e sarebbe smentito da un terzo dei
suoi utenti. È il modo più comune in cui un cruscotto tutto verde nasconde un
servizio in rosso.

In produzione si presenta anche un caso che la simulazione non contiene: la
media migliora mentre la p95 o la p99 peggiorano. È un peggioramento, e va
trattato come un guasto. Il controllo appartiene al primo dei tre livelli
descritti in {doc}`Sorvegliare un modello vivo </MLOps/monitoring-e-drift>`,
quello che stabilisce se il servizio è attivo e risponde in tempo, prima ancora
di chiedersi se risponde *bene*; qui lo si applica alle due attese della
generazione.

## La leva che resta: riusare il prefisso

Una volta deciso come servire le richieste e come alternare la lettura del
prompt e la scrittura della risposta, quale intervento resta per ridurre
l'attesa della prima parola? Ne resta soprattutto uno, che non riguarda il
modello ma il traffico: nei sistemi reali le richieste non sono indipendenti fra
loro, perché cominciano quasi tutte allo stesso modo.

`````{tab} Elementare

In uno studio notarile ogni atto comincia con le stesse quattro pagine di
premesse, e solo dalla quinta si parla del caso specifico. Un copista che
trascrivesse ogni atto da capo riscriverebbe quelle pagine centinaia di volte;
gli basta tenerne una copia pronta e aggiungere solo il seguito.

Nei sistemi che servono modelli generativi succede lo stesso, e tre casi coprono
quasi tutto il traffico. L'istruzione di sistema (le righe che spiegano al
modello come comportarsi) è identica per tutti gli utenti. Un documento allegato
su cui si fanno dieci domande arriva identico dieci volte. Una conversazione, al
decimo turno, rimanda i nove turni precedenti più l'ultima domanda, e il modello
ha già letto almeno una volta tutti quei nove turni.

Gli appunti che il modello prende su un pezzo di testo dipendono solo da quel
pezzo e da ciò che lo precede: [se l'inizio di due testi è identico, anche gli
appunti sull'inizio sono identici]{.pt-matita}. L'inizio deve però essere
identico segno per segno: se cambia una virgola nella prima pagina, da quel
punto in poi il copista deve ricominciare a scrivere.

Riprendiamo la conversazione di {numref}`fig-costo-per-caso-uso`, con 250 token
per turno (la domanda più la risposta), e allunghiamola a dieci turni: al primo
turno il modello elabora, fra letti e scritti, 250 token, al secondo 500, al
terzo 750, e così via. Rileggere tutto ogni volta comporta $250 \times
(1+2+\dots+10) = 13\,750$ token; riusando gli appunti, invece, il modello ne
elabora 250 per turno, cioè $250 \times 10 = 2\,500$ in tutto, cinque volte e
mezzo di meno. Il risparmio riguarda il lavoro, e quindi l'attesa e la memoria;
quanta parte ne arrivi sulla fattura lo decide chi vende il servizio.

Il riuso conviene tanto più quanto più la conversazione va avanti. Se si
rilegge da capo, infatti, ogni turno costa 250 token in più del turno
precedente, mentre con il riuso ogni turno ne costa sempre 250: a venti turni
il risparmio sale a dieci volte e mezzo.

Lo scaffale delle copie pronte, però, ha una capienza limitata: quando si
riempie, si buttano via i fascicoli che nessuno chiede da più tempo. Chi torna
dopo un'ora, quindi, trova il suo atto da ricopiare da capo.

`````

`````{tab} Superiore

Nell'attenzione causale la coppia $(\mathbf{k}, \mathbf{v})$ della posizione
$j$ dipende solo dai token $1, \dots, j$. [Due richieste che condividono un
prefisso hanno quindi, per quelle posizioni, la stessa KV cache in aritmetica
esatta]{.pt-matita}, a parità di pesi, precisione, eventuale adattatore LoRA e
codifica posizionale. Ricalcolata dentro un batch di forma diversa, la cache
può differire nelle ultime cifre, per la stessa non associatività della somma i
cui effetti emergono già con il batching dinamico; riusarla, quindi, non è meno
esatto che ricalcolarla. La chiave del riuso è la sequenza esatta degli
identificativi dei token, non la stringa di testo.

Il meccanismo di riferimento è la **RadixAttention** di SGLang
{cite}`zheng2024sglang`. La cache non è una tabella piatta, ma un **albero dei
prefissi** compresso (un radix tree), i cui archi sono sequenze di token e i cui
nodi puntano ai blocchi di KV cache. Una richiesta nuova percorre l'albero
finché i suoi token coincidono con quelli degli archi, riusa i blocchi trovati e
calcola il prefill solo per la parte restante; il ramo nuovo si innesta
nell'albero e resta disponibile per le richieste successive. La rimozione dei
blocchi segue la politica LRU, con un conteggio dei riferimenti che impedisce di
rimuovere i blocchi in uso; lo scheduler, inoltre, può ordinare la fila delle
richieste per affinità di prefisso, in modo da massimizzare i riscontri nella
cache prima che i rami vengano rimossi.

Il legame con la PagedAttention descritta in {doc}`LLMOps </MLOps/llmops>` è
diretto: la condivisione è possibile *perché* la KV cache è già paginata in
blocchi di dimensione fissa, indicizzati da una block table
{cite}`kwon2023efficient`. Condividere un blocco significa far puntare due block
table allo stesso blocco fisico e incrementare un contatore, secondo la stessa
idea del *copy-on-write* dei sistemi operativi. RadixAttention aggiunge l'indice
che rende la condivisione sistematica anche fra richieste diverse che arrivano
in momenti diversi, e non solo fra sequenze presenti nello stesso batch.

L'effetto sul TTFT è quasi proporzionale alla frazione di prompt trovata in
cache. In una conversazione di $n$ turni, ciascuno dei quali aggiunge $m$ token
(il prompt del turno $k$ è quindi lungo $k\,m$), il prefill totale scende da
$m\,n(n+1)/2$ a $m\,n$: passa da quadratico a lineare nel numero di turni, con
un risparmio di un fattore $(n+1)/2$.

`````

Il riuso comporta però un rischio, che riguarda la sicurezza e non le
prestazioni. Se la cache dei prefissi è condivisa fra clienti diversi, il
comportamento del server ne rivela il contenuto, perché un prefisso già
presente in cache ha un TTFT più basso. Chi attacca invia un testo scelto da
lui e cronometra l'arrivo della prima parola: se arriva stranamente in fretta,
sa che *qualcun altro* ha già inviato quel testo. Si tratta di un **canale
laterale** (*side channel*) basato sul tempo, cioè di un'informazione che
trapela da un effetto collaterale del calcolo e non dalla risposta. Gu e
colleghi lo hanno cercato, nell'autunno del 2024, presso diciassette fornitori
di modelli via API, e presso sette di loro hanno trovato una cache condivisa
fra tutti gli utenti {cite}`gu2025auditing`.

Oltre al tempo, anche l'ordine delle risposte può rivelare il contenuto della
cache. Uno scheduler che serve per prime le richieste con il prefisso più lungo
già in cache fa tornare per prime proprio quelle risposte, e su SGLang Wu e
colleghi sfruttano questo ordine per ricostruire il prompt di un altro utente,
un token alla volta {cite}`wu2025know`. L'attacco è affine all'inferenza di
appartenenza (il tentativo di stabilire dall'esterno se un dato era presente fra
quelli di addestramento), che il capitolo sull'AI responsabile tratta in
{doc}`Privacy e robustezza </AIResponsabile/privacy-e-robustezza>`; qui, al
posto dell'esempio di addestramento, c'è il prompt di un altro cliente.

Le difese riguardano il progetto del sistema, e non si ottengono regolando un
parametro: si partiziona la cache per cliente, e si condividono solo i prefissi
dichiaratamente pubblici, tipicamente l'istruzione di sistema del prodotto.

Il riuso pone una condizione anche sulla correttezza. La KV cache riusata
coincide con quella che il modello avrebbe calcolato soltanto se sono gli stessi
il modello, gli eventuali pesi aggiuntivi che lo specializzano (la LoRA vista
{doc}`dopo il pre-addestramento </Transformers/post-training>`) e la precisione
numerica, cioè il numero di cifre con cui sono rappresentati i suoi numeri. Se
la chiave con cui la cache cerca un prefisso non comprende tutte e tre queste
informazioni, un modello riceve i valori calcolati da un altro, e nessun errore
lo segnala.

## Quando la memoria finisce

Riusare il prefisso e riempire il batch chiedono la stessa risorsa, la memoria
per la KV cache, e questa memoria può finire in due momenti. Il primo è durante
la generazione, quando le risposte in corso hanno occupato tutti i blocchi di
memoria e una di esse ne chiede un altro per il token che sta scrivendo. Il
secondo riguarda la cache dei prefissi, quando per far posto si scarta un
prefisso che qualcuno chiederà di nuovo fra un'ora. In entrambi i casi la
domanda è la stessa: dove mettere i blocchi di KV cache che non trovano più
posto, e se convenga conservarli altrove o ricalcolarli.

`````{tab} Elementare

Lo scaffale del copista sta accanto al tavolo, nella stessa stanza, e la stanza
non si può allargare: lo spazio dato allo scaffale è tolto al tavolo. Quando lo
scaffale si riempie, i fascicoli che nessuno chiede da più tempo non devono per
forza finire al macero: si possono portare in archivio al piano di sotto, o
ancora più giù, in cantina. Fuori dalla scena, il piano di sotto è la memoria
del computer su cui è montata la scheda grafica, e la cantina è il suo disco.
Più si scende, più c'è posto, e più tempo serve per riprendere i fascicoli.

[Portare giù un fascicolo conviene se riprenderlo richiede meno tempo che
ricopiarlo]{.pt-matita}. Entrambi i tempi crescono con il numero di pagine del
fascicolo, e quindi la lunghezza del fascicolo pesa allo stesso modo sui due
piatti della bilancia: a decidere è quanto sono lente le scale rispetto alla
mano del copista. Se per scendere ci vuole un minuto a pagina e per ricopiare
due, conviene scendere, con dieci pagine come con cento. La bilancia si sposta
con i fascicoli lunghissimi, e a favore delle scale, perché lì ricopiare una
pagina diventa sempre più lungo: ogni riga nuova va confrontata con tutte
quelle precedenti.

Dal piano di sotto riprendere i fascicoli di solito conviene; quelli finiti in
cantina, a volte, si fa prima a ricopiarli. Conta anche il modo in cui si
trasportano: dieci scatoloni pieni salgono le scale più in fretta di cento
cartelline sciolte. In uno studio con molti copisti, infine, conviene affidare
ogni atto nuovo al copista che ha già in archivio le premesse giuste, a meno
che quel copista non sia sommerso di lavoro.

Lo stesso problema si presenta sul tavolo, durante il lavoro. Sul tavolo il
copista non copia: scrive gli atti nuovi, una riga alla volta, e accanto a
ciascuno tiene i propri appunti, che crescono a ogni riga. Quando il tavolo è
pieno e un atto ha bisogno di spazio per un appunto in più, uno degli atti deve
lasciare il tavolo, e lo lascia l'ultimo arrivato, perché chi aspetta da più
tempo ha la precedenza. L'atto esce insieme a tutti i suoi appunti, perché con
metà degli appunti altrove il lavoro non potrebbe continuare.

Quando l'atto torna sul tavolo, le strade sono di nuovo due. Gli appunti si
possono riprendere dall'archivio, oppure si buttano e si rifanno a partire dalle
righe già scritte, che restano e occupano poco spazio. Rifarli è molto più
rapido che la prima volta, quando ogni riga doveva aspettare la precedente
perché il copista la stava componendo; adesso le righe ci sono già tutte, e gli
appunti si rifanno in un colpo solo. Per questo rifare gli appunti, a volte,
conviene più che conservarli.

Quale strada convenga dipende anche da quanto spazio occupano gli appunti, una
grandezza che cambia da modello a modello: c'è il copista che per ogni riga
dell'atto riempie quattro righe di appunti, e quello che ne riempie una sola.
Rifare gli appunti costa a entrambi lo stesso tempo, perché si rifanno dalle
righe dell'atto; portarli su e giù è tanto più lento quanto più sono voluminosi.
Con quattro righe di appunti per ogni riga dell'atto le due strade si
equivalgono, o rifarli conviene di poco; con una riga sola, conservarli conviene
nettamente.

`````

`````{tab} Superiore

Quando i blocchi liberi finiscono, lo scheduler descritto dagli autori di vLLM
{cite}`kwon2023efficient` sospende (*preempt*) alcune sequenze in ordine inverso
d'arrivo, per restare fedele alla politica FCFS (chi aspetta da più tempo ha la
precedenza, e nessuna richiesta resta indietro per sempre). Ogni sequenza
sospesa viene rimossa per intero, con tutti i suoi blocchi o con nessuno, perché
una sequenza con una parte della cache fuori dalla GPU non può avanzare. Quando
la sequenza riprende, lo scheduler la ripristina in uno di due modi. Con lo
**swap** i blocchi vengono copiati nella memoria dell'host e poi riportati
indietro; con il **ricalcolo** vengono scartati e ricostruiti. Il ricalcolo
costa meno di quanto sembri: i token già generati si concatenano al prompt, e
l'intera cache si ricostruisce con un solo prefill, eseguito in parallelo,
invece di rifare uno per uno i passi di decode. Per un contesto di $L$ token, in
prima approssimazione,

$$
t_{\text{ricalcolo}} \approx \frac{2 N_p L}{P_{\text{eff}}}, \qquad
t_{\text{swap}} \approx \frac{L\, m_{\text{kv}}}{B_{\text{host}}}, \qquad
\frac{t_{\text{ricalcolo}}}{t_{\text{swap}}} =
\frac{2 N_p B_{\text{host}}}{P_{\text{eff}}\, m_{\text{kv}}},
$$

dove $N_p$ è il numero di parametri del modello, $m_{\text{kv}}$ il numero di
byte di KV cache per token, $P_{\text{eff}}$ il numero di FLOP al secondo che
la scheda sostiene in prefill e $B_{\text{host}}$ la banda effettiva fra host e
scheda. Le approssimazioni valgono sotto tre ipotesi. La prima è che il prefill
sia compute-bound, cioè che $L$ superi il ginocchio del roofline (qualche
centinaio di token): al di sotto, il ricalcolo costa almeno quanto la lettura
dei pesi, e il rapporto torna a dipendere da $L$. La seconda è che il termine
quadratico dell'attenzione resti minoritario rispetto a quello lineare. La
terza è che si conti un solo attraversamento del PCIe, il rientro, supponendo
che l'uscita al momento della sospensione si sovrapponga al calcolo; se non si
sovrappone, $t_{\text{swap}}$ raddoppia.

Con numeri tondi, $B_{\text{host}} = 25$ GB/s (un PCIe di quarta generazione) e
$P_{\text{eff}} = 5 \cdot 10^{14}$ FLOP/s, un modello da $7 \cdot 10^9$
parametri con attenzione multi-testa piena ($m_{\text{kv}} = 512$ KiB per token,
il valore calcolato in
{doc}`L'attenzione in pratica </Transformers/attenzione-in-pratica>`) dà
$2 \cdot 7\cdot10^9 \cdot 2{,}5\cdot10^{10} / (5\cdot10^{14} \cdot 524\,288)
\approx 1{,}3$, praticamente la parità. Lo stesso modello con GQA a otto teste
di chiavi e valori ($m_{\text{kv}} = 128$ KiB, la riga GQA della stessa tabella)
dà circa 5,3, e lo swap prevale nettamente. Se si conta anche l'uscita, i due
rapporti diventano 0,67 e 2,7: con l'attenzione piena prevale il ricalcolo, con
GQA resta in vantaggio lo swap.

La seconda ipotesi, quella sull'attenzione minoritaria, cade con i contesti
lunghi. Per quel modello il costo dell'attenzione causale nel prefill eguaglia
quello degli strati densi attorno ai 53 mila token; oltre questa lunghezza il
ricalcolo costa per token sempre di più, e quindi conservare la cache conviene
sempre di più.

La banda effettiva dipende poi dalla granularità dei trasferimenti: con blocchi
piccoli i trasferimenti sono numerosi e minuti, e la banda del PCIe crolla. Gli
autori di vLLM misurano, su OPT-13B (attenzione multi-testa piena, cioè il primo
dei due casi) e su una A100, che il ricalcolo conviene con blocchi piccoli, lo
swap con blocchi grandi, e che fra 16 e 64 token per blocco le due strategie si
equivalgono. Nella versione più recente di vLLM il ricalcolo è diventato il
comportamento predefinito, perché nella nuova architettura costa meno.

Lo stesso calcolo governa la cache dei prefissi quando la si estende oltre la
GPU. I blocchi rimossi dall'albero dei prefissi, invece di essere scartati,
scendono lungo una gerarchia di memorie: la memoria dell'host, gli SSD locali e,
in un cluster, la memoria e i dischi di altre macchine raggiunte via rete. Un
riscontro in un livello di banda $B_{\text{liv}}$ conviene se
$L\, m_{\text{kv}}/B_{\text{liv}} < 2N_pL/P_{\text{eff}}$, cioè [se ricaricare
la cache costa meno che rifare il prefill]{.pt-matita}, e il margine si riduce a
ogni livello.

Mooncake {cite}`qin2025mooncake`, la piattaforma che serve il chatbot Kimi, è
costruita attorno a questa idea. Separa prefill e decode; riunisce in una cache
globale di KV la DRAM, gli SSD e le schede di rete poco utilizzati del cluster;
e ha uno scheduler che sceglie dove inviare ogni richiesta confrontando il
prefisso già presente con il carico delle istanze, e che può anche spostare la
cache o ricalcolarla. Su tracce reali gli autori misurano una capacità effettiva
più alta del 59-498% rispetto ai sistemi di riferimento, a seconda della soglia
imposta alla pausa fra un token e l'altro.

`````

## Misurare in venti righe

I numeri delle due configurazioni vengono da una simulazione di venti righe. Per
ogni richiesta arrivata in dieci secondi, la simulazione estrae a caso un TTFT e
un TPOT, li confronta con le due promesse (gli SLO di
{doc}`Servire un modello </MLOps/deployment-e-serving>`, che nel codice si
chiamano `SLO_TTFT` e `SLO_TPOT`) e ne ricava throughput, goodput e percentili.

I tempi sono estratti da una distribuzione **lognormale**, con la riga
`rng.lognormal`: è la distribuzione di una grandezza il cui logaritmo segue la
curva a campana. Per i tempi di servizio è una scelta comune, perché concentra
le richieste attorno a un valore tipico, ne lascia poche, sempre più rare, verso
i tempi lunghi (la coda della distribuzione) e non produce mai un tempo
negativo. Resta comunque un'ipotesi del modello: le latenze reali hanno spesso
code più pesanti e più di un picco, per esempio uno per le richieste trovate in
cache e uno per le altre.

```python
import numpy as np

rng = np.random.default_rng(0)

SLO_TTFT, SLO_TPOT = 0.500, 0.050   # obiettivi dichiarati: 500 ms e 50 ms
FINESTRA = 10.0                     # secondi di traffico osservato

def misura(nome, n, ttft_mediano, tpot_mediano, sigma=0.35):
    """Simula n richieste servite nella finestra e ne riassume le metriche."""
    ttft = rng.lognormal(np.log(ttft_mediano), sigma, n)  # code lunghe a destra
    tpot = rng.lognormal(np.log(tpot_mediano), sigma, n)
    ok = (ttft <= SLO_TTFT) & (tpot <= SLO_TPOT)          # rispetta ENTRAMBE
    sfora = (ttft > SLO_TTFT).mean()                      # guarda solo il TTFT
    p50, p95, p99 = np.percentile(ttft, [50, 95, 99]) * 1000
    print(f"{nome:<9}{n / FINESTRA:8.1f}{ok.sum() / FINESTRA:9.1f}{ok.mean():10.1%}"
          f"{sfora:9.1%}{ttft.mean() * 1000:9.0f}{p50:7.0f}{p95:7.0f}{p99:7.0f}")

print(f"{'config':<9}{'ric/s':>8}{'good/s':>9}{'conformi':>10}{'TTFT>SLO':>9}"
      f"{'TTFTmed':>9}{'p50':>7}{'p95':>7}{'p99':>7}")
misura("batch 16", 200, 0.28, 0.028)
misura("batch 64", 320, 0.43, 0.043)
```

```text
config      ric/s   good/s  conformi TTFT>SLO  TTFTmed    p50    p95    p99
batch 16     20.0     18.5     92.5%     3.5%      297    285    486    530
batch 64     32.0     15.8     49.4%    33.4%      457    429    729    893
```

La tabella riporta le due configurazioni già confrontate, e le sue due colonne
di percentuali contano cose diverse. La colonna `conformi` è la quota di
richieste che rispettano entrambe le promesse, quella sul primo token e quella
sul ritmo; la colonna `TTFT>SLO` guarda solo la prima promessa e conta le
richieste che la superano, indipendentemente dal ritmo. Per questo, con batch da
64, si legge sia che una richiesta su tre supera il mezzo secondo, sia che una
su due non rispetta le promesse: sono due bocciature diverse, e la seconda
comprende la prima.

Se si fanno girare le stesse venti righe su misure reali invece che su numeri
estratti a caso, e le si ripete a ogni finestra di dieci secondi, si ottiene lo
scheletro di un cruscotto: throughput, goodput e percentili bastano per sapere
se un servizio che genera testo sta funzionando. Sui percentili alti serve però
un'avvertenza. In una finestra di dieci secondi, a venti richieste al secondo,
ci sono duecento richieste, e la p99 dipende dalle due o tre più lente: da una
finestra all'altra oscilla parecchio anche se nel servizio non è cambiato
niente. Per sorvegliarla servono finestre che contengano migliaia di richieste,
più lunghe o sommate su più repliche.

## Che cosa vuol dire funzionare

Queste metriche stabiliscono in concreto che cosa voglia dire funzionare per
questo servizio, e non sono una contabilità da presentare a fine mese.
Sceglierle equivale a decidere quali richieste contano e quali no, e ogni
ottimizzazione successiva andrà nella direzione indicata da quella scelta. Un
sistema ottimizzato sul throughput diventerà bravissimo a servire male molte
richieste; un sistema ottimizzato sul TTFT medio diventerà bravissimo a
nascondere la coda lenta a chi guarda i grafici. È lo stesso avvertimento già
dato per le metriche di un classificatore e per i surrogati del giudizio umano:
[ottimizzare rispetto a una misura sbagliata non produce un fallimento evidente,
ma un successo apparente]{.pt-matita}.

`````{tab} Elementare
```{admonition} Da ricordare
:class: important
- Per un modello che genera testo, come per un menù degustazione, la velocità
  non si descrive con un numero solo. C'è l'attesa della prima parola (TTFT),
  che dipende dalla fila e dalla lunghezza del prompt da leggere, e c'è la pausa
  fra una parola e la successiva (TPOT), cioè il ritmo con cui il testo scorre.
  Due sistemi che finiscono nello stesso istante possono risultare l'uno
  piacevole e l'altro irritante.
- Leggere il prompt e generare le parole sono due lavori opposti: la lettura
  tiene la macchina occupata con molto lavoro utile, la generazione la costringe
  a scaldarsi ogni volta per un foglio solo. Sulla stessa scheda un lavoro
  blocca l'altro, e i rimedi sono due: dividere il prompt lungo in pezzi e
  inserire fra un pezzo e l'altro le parole di tutte le altre richieste (la
  cassa che alterna il carrello pieno e chi ha in mano solo il pane), oppure
  separare i reparti, a costo di trasferire gli appunti presi durante la
  lettura.
- Il goodput conta solo le richieste servite entro le promesse dichiarate.
  Servirne di più insieme alza il numero dei coperti e abbassa quello dei
  clienti soddisfatti: nell'esempio, $+60\%$ di richieste servite e $-15\%$ di
  richieste servite *bene*.
- Le medie mentono: si guardano i percentili alti (p95 e p99, il tempo entro cui
  arrivano 95 e 99 richieste su cento), riportati separatamente per ciascuna
  delle due attese. Quando una risposta attende venti richieste lanciate
  insieme, attende la più lenta: se una richiesta su cento è lenta, la
  probabilità che almeno una delle venti lo sia arriva al $18\%$. Una media che
  migliora mentre il caso peggiore peggiora è un peggioramento.
- L'intervento che resta è riusare l'inizio dei testi: l'istruzione di sistema,
  il documento allegato e la cronologia della conversazione si ripetono identici
  a ogni richiesta, come le pagine di premesse dello studio notarile. Tenerne
  pronti gli appunti e ricopiare solo il seguito accorcia l'attesa della prima
  parola, e il vantaggio cresce con la lunghezza della conversazione.
- Se quegli appunti sono condivisi fra utenti diversi, una risposta
  insolitamente rapida rivela che qualcun altro aveva già inviato quel testo. Si
  tengono separati per cliente e si condivide solo ciò che è dichiaratamente
  pubblico.
- Quando la memoria per gli appunti finisce, gli appunti che non trovano più
  posto si portano in archivio, al piano di sotto o in cantina, oppure si
  buttano e si rifanno dalle righe già scritte. Per una risposta a metà, rifarli
  è molto più rapido della prima volta, perché si rifanno tutti insieme. La
  lunghezza del fascicolo pesa allo stesso modo sulle due strade: a decidere
  sono la lentezza delle scale e lo spazio occupato dagli appunti, e con
  fascicoli lunghissimi conservare conviene sempre di più.
```
`````

`````{tab} Superiore
```{admonition} Da ricordare
:class: important
- Per un modello che genera, la latenza non è un numero solo. Si scompone in
  TTFT, l'attesa del primo token vista dal cliente, fatta di fila, prefill e
  rete, e quindi crescente con la lunghezza del prompt, e in TPOT o ITL, la
  pausa fra token successivi, dovuta alla fase di decode, che è memory-bound;
  le due parti si ricompongono come $T = \text{TTFT} + (N_{\text{out}} -
  1)\,\text{TPOT}$. Per un testo letto in streaming la velocità percepita è
  $1/\text{TPOT}$; per una risposta che si usa solo completa conta $T$.
- Prefill e decode impegnano la GPU in modo opposto. L'intensità aritmetica è
  pari al numero di token elaborati insieme, per cui il prefill di un prompt di
  almeno qualche centinaio di token è compute-bound, mentre il decode è
  memory-bound. Sulla stessa GPU una fase blocca l'altra; i rimedi sono il
  chunked prefill {cite}`agrawal2024taming`, che divide il prompt in pezzi e li
  intercala ai passi di decode, e la disaggregazione {cite}`zhong2024distserve`,
  che assegna le due fasi a GPU diverse, con l'onere di trasferire la KV cache.
- Il goodput conta solo le richieste servite entro gli obiettivi dichiarati:
  allargare il batch alza il throughput, ma può abbassare il goodput
  (nell'esempio, $+60\%$ di richieste servite e $-15\%$ di richieste servite
  *bene*). È quindi la misura che rende visibile il compromesso fra throughput e
  latenza.
- Le medie mentono: p50, p95 e p99 vanno riportati per ciascuna metrica. Nel
  fan-out le code si compongono, perché si attende la più lenta di $n$ chiamate
  parallele ($1 - 0{,}99^{20} \approx 18\%$ con venti) {cite}`dean2013tail`; in
  una catena sequenziale, invece, i tempi si sommano e la coda relativa si
  restringe, ma il rischio di superare lo SLO viene dal totale. Una media che
  migliora mentre la p99 peggiora è una regressione.
- Il riuso del prefisso è l'intervento che resta: l'istruzione di sistema, i
  documenti allegati e la cronologia della conversazione rendono identica una
  parte della KV cache. Un albero dei prefissi condivide questa parte fra
  richieste diverse {cite}`zheng2024sglang`, il che è possibile perché la cache
  è già paginata in blocchi {cite}`kwon2023efficient`, e in una conversazione
  porta il prefill totale da quadratico a lineare nel numero di turni.
- La cache condivisa, però, è un canale laterale fra utenti: un TTFT
  anormalmente basso {cite}`gu2025auditing`, o l'ordine delle risposte sotto uno
  scheduler che privilegia i prefissi in cache {cite}`wu2025know`, rivela che
  quel prefisso era già stato inviato da qualcuno. Si partiziona per cliente e
  si condividono solo i prefissi pubblici.
- Quando i blocchi finiscono, vLLM sospende le sequenze arrivate per ultime e le
  ripristina con lo swap sulla memoria dell'host o con il ricalcolo, che
  ricostruisce la cache con un solo prefill. Il rapporto fra i due tempi,
  $2N_pB_{\text{host}}/(P_{\text{eff}} m_{\text{kv}})$, non dipende dalla
  lunghezza del contesto finché il prefill è compute-bound e l'attenzione resta
  minoritaria; con i contesti molto lunghi conservare la cache conviene sempre
  di più. Lo stesso calcolo stabilisce se una cache dei prefissi estesa
  all'host, agli SSD e al cluster {cite}`qin2025mooncake` convenga più del
  prefill rifatto.
```
`````

Le metriche dicono quanto bene si serve, ma lasciano aperta una domanda: quante
repliche occorrono per servire a questo livello, e con quale spesa. Se ne occupa
{doc}`Quante repliche accendere </MLOps/capacita-e-costo>`, che dal goodput
ricava la capacità di una replica e, da questa, il numero di repliche da tenere
accese e il costo di ogni token.
