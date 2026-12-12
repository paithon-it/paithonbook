---
titolo_ricerca: "FlashAttention: attenzione veloce e senza sprechi"
descrizione: "Come FlashAttention calcola l'attenzione a tessere senza scrivere
  la matrice completa in memoria: il problema, l'idea, il guadagno e i suoi
  limiti."
---
# FlashAttention: l'attenzione che non spreca memoria

Chiedere a un modello di riassumere un romanzo intero, o di rispondere a
domande su un contratto di cento pagine, fino a pochi anni fa era fuori
portata, e uno dei motivi era la memoria. Per confrontare ogni parola del testo
con tutte le altre, infatti, l'attenzione costruisce una matrice di punteggi,
cioè una tabella con una riga e una colonna per ogni parola, che cresce con il
*quadrato* della lunghezza del testo. Se le parole raddoppiano, la matrice
diventa quattro volte più grande; se si moltiplicano per dieci, diventa cento
volte più grande.

A un certo punto la matrice non entra più nella memoria della GPU, e anche
quando ci entra, spostarla avanti e indietro richiede più tempo dei calcoli che
servono a riempirla. FlashAttention ha spostato questo limite con un'idea che
si riassume in una frase: [quella matrice non viene mai scritta]{.pt-matita}.

Per capire l'idea serve prima sapere *che cosa* calcola l'attenzione, il
meccanismo su cui sono costruiti i modelli linguistici. La {doc}`sezione sulla
matematica dei modelli linguistici </Matematica/matematica-llm>` l'ha descritta
come una media pesata, e il {doc}`capitolo sui Transformer
</Transformers/overview>` ne spiegherà il *perché*. Alla GPU interessano
soltanto i tre passi del calcolo, che deve eseguire in fretta su un testo di
$N$ posizioni (i token, cioè le parole o i pezzi di parola). Ciascuna posizione
ha tre vettori di $d_k$ numeri, la *query*, la *key* e il *value*, che formano
le righe di tre matrici $\mathbf{Q}$, $\mathbf{K}$ e $\mathbf{V}$.

Nel primo passo ogni posizione viene confrontata con tutte le altre, e ogni
confronto produce un punteggio di somiglianza. I punteggi formano la grande
matrice $\mathbf{S} = \mathbf{Q}\mathbf{K}^\top/\sqrt{d_k}$, di dimensione
$N \times N$. Nel secondo passo la softmax trasforma i punteggi di ciascuna riga
in percentuali che sommano a cento: sono i pesi
$\mathbf{P} = \text{softmax}(\mathbf{S})$, un'altra matrice $N \times N$. Nel
terzo passo i pesi stabiliscono in quale proporzione combinare i value, e il
risultato è $\mathbf{O} = \mathbf{P}\mathbf{V}$.

Ad esempio, se la parola «salta» assegna il 70% del peso a «gatto», il 20% a
«muro» e il resto alle altre parole, il suo risultato è composto per sette
decimi dal value di «gatto», per due decimi da quello di «muro» e per l'ultimo
decimo dai value delle altre parole. In generale, ogni parola ottiene così un
riassunto del resto della frase, in cui ciascuna delle altre parole conta in
proporzione a quanto le interessa.

Nel capitolo sui Transformer la domanda sarà *quale* informazione l'attenzione
raccoglie. Su una GPU la domanda è un'altra, e riguarda soltanto l'hardware:
*come* eseguire quei tre passi senza che il tempo se ne vada nel trasferire dati
da e verso la memoria.

`````{tab} Elementare
Per capire le dimensioni del problema basta contare. Se le parole sono mille e
ciascuna va confrontata con tutte, i confronti sono un milione; con diecimila
parole diventano cento milioni. La tabella che raccoglie questi confronti è
l'oggetto ingombrante di tutta la storia: nessuno la vuole come risultato,
serve soltanto come passaggio intermedio, e scriverla è uno spreco.

Prima di trasformare i punteggi in percentuali bisogna prendere una
precauzione. Il punteggio di somiglianza fra due parole si ottiene confrontando
numero per numero le due liste che le descrivono, e ciascuna lista contiene
decine di numeri. Più numeri ci sono, più i punteggi finiscono lontani gli uni
dagli altri; se la distanza diventa troppo grande, alla parola con il punteggio
più alto va tutta la percentuale e alle altre resta zero, e il confronto non
dice più niente.

Per evitarlo, prima di calcolare le percentuali si dividono tutti i punteggi per
uno stesso numero. Una sola divisione, uguale per tutti, lascia intatta la
graduatoria delle parole più e meno somiglianti e tiene i numeri in una scala
maneggevole.
`````

`````{tab} Superiore
In simboli, i tre passi si scrivono in una sola formula:

$$
\text{Attention}(\mathbf{Q},\mathbf{K},\mathbf{V}) = \text{softmax}\!\big(\mathbf{Q}\mathbf{K}^\top/\sqrt{d_k}\big)\mathbf{V},
$$

con la softmax applicata riga per riga. La divisione per $\sqrt{d_k}$ mantiene i
punteggi in un intervallo in cui la softmax non satura. Se le componenti dei
vettori sono indipendenti, a media nulla e varianza unitaria, il prodotto
scalare di due vettori di dimensione $d_k$ ha infatti varianza $d_k$, e la
divisione per $\sqrt{d_k}$ la riporta a uno {cite}`vaswani2017attention`.

Il costo dipende dalle due matrici $N \times N$ che compaiono nella formula,
$\mathbf{S}$ e $\mathbf{P}$: sono risultati intermedi e non fanno parte
dell'uscita, ma nella forma standard vanno scritti in memoria.
`````

## Il problema è la memoria, non i calcoli

Si potrebbe pensare che l'attenzione sia lenta perché richiede *molti calcoli*.
I calcoli sono davvero molti, ma nella forma standard [a determinare il tempo
non sono loro ma il movimento dei dati]{.pt-matita}, come accade spesso su una
GPU. È la situazione che il roofline descrive nella {doc}`sezione sulla memoria
<gerarchia-memoria>`.

`````{tab} Elementare
Con mille parole la tabella ha mille righe e mille colonne, cioè un milione di
caselle. Riempirla richiede molti conti, ma fin qui niente di grave. Il
problema è *dove* mettere la tabella. Sul tavolo di lavoro veloce, il ripiano
accanto a chi calcola, non ci sta: la GPU deve scriverla nel magazzino lontano,
tornare a prenderla per il secondo passo (le percentuali), scrivere in
magazzino anche le percentuali e tornare *di nuovo* a prenderle per il terzo
passo (la media). Sono quattro viaggi al magazzino per una tabella enorme che,
alla fine, non serviva conservare.

È come dover tenere la sfoglia in fondo al magazzino, perché sul tavolo non ci
sta, e correre fin là a ogni operazione: una volta per portarcela, una per
riprenderla e tagliarla, una per riportarci i pezzi e una per riprenderli e
infornarli. Il tempo si perde nelle corse, non nel taglio.

Quanto tempo si perde si può calcolare. Il confronto fra due parole non si fa
con un colpo d'occhio, ma numero per numero: con una sessantina di numeri per
ciascuna parola servono poco più di cento operazioni per ogni casella della
tabella. Ogni casella, però, contiene un numero solo, cioè due byte da portare
in magazzino, quindi le operazioni sono una sessantina per ogni byte spostato.
Con le macchine di oggi, invece, il pareggio (il punto in cui il lavoro al
tavolo dura quanto la corsa) sta oltre le centocinquanta operazioni per byte.
Per questo anche il confronto, che è la parte più laboriosa, tiene occupato chi
lavora sì e no per quattro decimi del tempo (una sessantina su centocinquanta),
e per il resto del tempo lo lascia ad aspettare.

Si potrebbero fare due lavorazioni con un viaggio solo, portando il mattarello
insieme al coltello. Non basta, però, perché la sfoglia deve comunque finire in
magazzino, e la corsa dura ancora più del lavoro. Bisogna evitare del tutto di
portarcela.
`````

`````{tab} Superiore
Consideriamo una sequenza di lunghezza $N$ e teste di dimensione $d_k$.
L'attenzione materializza due matrici $N \times N$, i punteggi
$\mathbf{S} = \mathbf{Q}\mathbf{K}^\top/\sqrt{d_k}$ e i pesi
$\mathbf{P} = \text{softmax}(\mathbf{S})$. Il calcolo richiede $O(N^2 d_k)$
FLOP, ma a limitare le prestazioni è la memoria: $\mathbf{S}$ e $\mathbf{P}$
occupano $O(N^2)$ byte, e vengono scritte nella HBM e rilette più volte. Si
scrive $\mathbf{S}$, la si rilegge per la softmax, si scrive $\mathbf{P}$ e la
si rilegge per il prodotto con $\mathbf{V}$.

Ad esempio, con $N = 8192$ una sola matrice $\mathbf{S}$ ha
$N^2 \approx 67$ milioni di elementi, che in `float16` (2 byte per elemento)
occupano circa $134$ MB (*per testa, per strato*). La memoria occupata cresce
con il quadrato della lunghezza, e con essa il traffico verso la HBM.

Sul roofline l'attenzione è il tipico esempio di operazione memory-bound. Si
legge spesso, però, una spiegazione sbagliata: che i due prodotti fra matrici
siano compute-bound, e che a rallentare tutto sia la softmax che sta fra i
due. In realtà il prodotto che dà
$\mathbf{S}$ ha uscita $N \times N$ e **dimensione interna** $d_k$, cioè 64 o
128, mentre quello che usa $\mathbf{P}$ legge un operando $N \times N$ e
produce $N \times d_k$. In entrambi il traffico è dominato dalla matrice
$N \times N$, scritta dal primo e letta dal secondo, e al crescere di $N$
l'intensità aritmetica tende a $2N^2 d_k / (2N^2) = d_k$.

Con $N = 8192$ e $d_k = 64$ in `float16` l'intensità vale 63 FLOP/byte, mentre
il ginocchio del roofline sta a 161 su A100 e a 295 su H100. Anche i due
prodotti fra matrici, presi da soli, sono quindi memory-bound, e userebbero al
più il 39 % del picco di calcolo. Con $d_k = 128$ l'intensità sale a 124, che
resta comunque sotto il ginocchio di entrambe le schede.

Le operazioni della softmax che sta in mezzo (gli esponenziali, le riduzioni per
riga, le scritture e le riletture della matrice $N \times N$) hanno intensità
quasi nulla, e dimezzano ancora il rapporto. Lo mostra il bilancio
dell'attenzione intera, sempre con $N = 8192$ e $d_k = 64$ in `float16`. I
calcoli sono i $2N^2 d_k$ FLOP del primo prodotto, altrettanti del secondo e
circa 5 operazioni per elemento della softmax (il confronto per il massimo, la
sottrazione, l'esponenziale, la somma e la divisione): in tutto circa
$17{,}5$ GFLOP. I byte sono quelli di quattro passaggi della matrice
$N \times N$ (si scrive $\mathbf{S}$, la si rilegge, si scrive $\mathbf{P}$, la
si rilegge) a 2 byte per elemento, più la piccola quantità di $\mathbf{Q}$,
$\mathbf{K}$, $\mathbf{V}$ e dell'uscita: in tutto circa $541$ MB. Per
l'attenzione intera, non fusa, il rapporto è di 32 FLOP/byte.

Nella forma standard, dunque, nessuna parte dell'attenzione è compute-bound.
Non basta nemmeno fondere la sola softmax con uno dei due prodotti, perché
resterebbe comunque una matrice $N \times N$ da scrivere e rileggere. Il rimedio
è non scrivere mai $\mathbf{S}$ nella HBM, e per farlo bisogna fondere in un
solo kernel tutti e tre i passi, con il tiling e la online softmax.
`````

## L'idea: lavorare a tessere, mai scrivere la matrice

La svolta arriva nel 2022, quando Tri Dao e colleghi propongono
**FlashAttention** {cite}`dao2022flashattention`. Il loro punto di partenza è
che la matrice $N \times N$ è soltanto un risultato *intermedio*: alla fine
serve l'uscita, non la matrice dei punteggi, e non c'è ragione di scriverla.
L'algoritmo è **IO-aware** («IO» sta per *input/output*, cioè l'entrata e
l'uscita dei dati dalla memoria): ottimizza il movimento dei dati anziché i
calcoli, e dà il risultato esatto, senza alcuna approssimazione.

FlashAttention si basa su due tecniche ({numref}`fig-flash-attention`). La
prima è il tiling, lo stesso principio della {doc}`sezione sul GEMM
<gemm-e-tensor-core>`: si carica una tessera nella memoria veloce e la si riusa.
Qui però le tessere non si ritagliano nella matrice dei confronti, che non
esisterà mai, ma nell'elenco delle posizioni del testo: si tiene fermo un
piccolo gruppo di posizioni e si fanno scorrere davanti a esso tutte le altre,
un blocco alla volta.

La seconda tecnica è la **online softmax**, proposta nel 2018 da Milakov e
Gimelshein per calcolare in una sola passata il massimo e la somma di cui la
softmax ha bisogno {cite}`milakov2018online`. Con questa tecnica le percentuali
si calcolano *a pezzi*, invece che tutte insieme.

```{figure} ../figures/flash-attention-tiling.svg
:name: fig-flash-attention
:alt: "A sinistra la matrice dei punteggi S uguale Q per K trasposto, N per N, disegnata come griglia e barrata da una grande X: la matrice che FlashAttention non scrive mai nella memoria HBM. A destra lo schema: una shared memory on-chip tiene un tile fisso di Q e un blocco corrente di K e V; sotto, i blocchi di K e V scorrono uno per volta dalla HBM verso la shared memory; un accumulatore aggiorna a ogni blocco l'output O e le due statistiche del softmax, il massimo corrente m e la somma corrente l; alla fine l'uscita è O diviso l, ed è esatta."
:width: 90%

La grande matrice dei confronti, $\mathbf{S}$, non viene mai scritta: a
sinistra è sbarrata, e la scritta $O(N^2)$ indica la memoria che richiederebbe,
una quantità che cresce con il quadrato della lunghezza. Nella memoria veloce
resta ferma una manciata di righe di $\mathbf{Q}$, e i blocchi di $\mathbf{K}$
e $\mathbf{V}$ le scorrono davanti uno alla volta. A ogni blocco si aggiornano
il risultato e due soli numeri di riepilogo, il massimo $m$ e la somma $l$, che
bastano a calcolare le percentuali dopo l'ultimo blocco. L'uscita finale
coincide con quella del calcolo in un colpo solo, a meno dell'ultima cifra,
perché le stesse somme si fanno in un altro ordine.
```

`````{tab} Elementare
Sul tavolo di lavoro tieni ferma una manciata di parole, quelle di cui ti stai
occupando in quel momento (una *tessera*, come quelle della moltiplicazione fra
matrici), e fai passare davanti a loro il resto del testo a blocchetti. Prendi
il primo blocchetto di parole con cui confrontarle, calcoli i punteggi e
aggiorni il risultato; poi butti via quel blocchetto, prendi il successivo, e
così via fino alla fine del testo. In ogni istante, sul tavolo c'è soltanto un
piccolo pezzo della tabella.

Così la tabella da un milione di caselle non viene mai scritta da nessuna
parte, e i viaggi al magazzino diminuiscono. Il risultato resta quello che si
otterrebbe con la tabella intera, perché le somme sono le stesse, fatte in un
altro ordine; come accade a ogni somma fatta a rate, i due risultati possono
differire al più nell'ultima cifra.

Quanto è grande un blocchetto? Quanto ci sta sul tavolo insieme alla manciata di
parole ferme, e niente di più: la misura dipende dal tavolo, non dalla
lunghezza del testo.

I viaggi, però, non spariscono. Per ogni nuova manciata di parole da elaborare,
tutto il resto del testo deve passare di nuovo sul tavolo, quindi il numero dei
viaggi continua a crescere con il quadrato della lunghezza, come prima. La
differenza è che ogni carico, una volta arrivato, serve a tutte le parole ferme
sul tavolo invece che a una sola. Con le dimensioni in uso oggi i viaggi si
dividono così per un numero dell'ordine della decina (circa nove, nelle misure
di chi ha inventato il metodo). Per un lavoro che passava la maggior parte del
tempo ad aspettare, è un guadagno enorme.

Lo svantaggio arriva più tardi, quando la rete impara: dopo aver letto il testo
in avanti, ripercorre il cammino all'indietro per capire quali numeri
correggere, e in questo secondo passaggio avrebbe bisogno dei punteggi che sono
stati buttati via. Poiché non li ha più, deve ricalcolarli. [Si fa quindi
qualche conto in più, in cambio di molti viaggi in meno]{.pt-matita}. Lo scambio
conviene, perché una GPU esegue i calcoli quasi senza fatica, mentre i viaggi la
rallentano.

Resta una difficoltà: come fai a calcolare delle *percentuali* se non hai ancora
visto tutti i punteggi? Per calcolare una percentuale ti serve il totale, e
conosci il totale soltanto alla fine. La soluzione si chiama *online softmax*, e
consiste nell'aggiornare il totale man mano che i punteggi arrivano.
`````

`````{tab} Superiore
Formalmente, si suddividono $\mathbf{Q}$, $\mathbf{K}$, $\mathbf{V}$ in blocchi
di righe. Fissato il blocco di query $\mathbf{Q}_i$, si itera sui blocchi
$(\mathbf{K}_j, \mathbf{V}_j)$: si caricano $\mathbf{K}_j, \mathbf{V}_j$ in
shared memory, si calcola la tessera di punteggi
$\mathbf{S}_{ij} = \mathbf{Q}_i \mathbf{K}_j^\top/\sqrt{d_k}$ e si aggiorna
l'uscita *sul posto*, senza mai scrivere l'intera matrice $\mathbf{S}$ in HBM.

Qui $\mathbf{Q}_i$ è il blocco di query corrente, che resta fermo in shared
memory, e $\mathbf{K}_j, \mathbf{V}_j$ è il blocco di key e value in transito.
La tessera di punteggi $\mathbf{S}_{ij}$ ha dimensione $B_r \times B_c$, cioè
$B_r$ righe di query per $B_c$ key, e non copre l'intera riga di $\mathbf{S}$.
Il kernel sceglie le due misure del blocco in base alla quantità di shared
memory di cui dispone.

Quest'ordine dei cicli, con il blocco di query fermo e $\mathbf{K},\mathbf{V}$
che scorrono, è quello reso canonico dalla seconda versione dell'algoritmo,
FlashAttention-2; l'articolo del 2022 annidava i due cicli al contrario, ma
l'idea è la stessa. La memoria on-chip contiene soltanto le tessere correnti,
mentre dalla HBM $\mathbf{K},\mathbf{V}$ vengono letti una volta per ogni blocco
di query, e la matrice $\mathbf{S}$ non vi passa mai. La memoria aggiuntiva
scende così da $O(N^2)$ a $O(N)$, perché restano da scrivere soltanto l'uscita e
le statistiche di riga.

Contrariamente a quanto si sente ripetere, sui FLOP l'algoritmo non risparmia
nulla. Nel passaggio in avanti i calcoli sono quelli di prima, a meno del
riscalamento dell'accumulatore a ogni blocco (il lavoro aggiuntivo, diverso dai
prodotti fra matrici, che FlashAttention-2 riduce). Nel passaggio all'indietro,
invece, i calcoli aumentano. Poiché $\mathbf{S}$ e $\mathbf{P}$ non sono state
salvate, il `backward` deve ricalcolarle a partire da $\mathbf{Q}, \mathbf{K},
\mathbf{V}$, e per farlo basta aver salvato l'uscita e le statistiche di riga.
Il bilancio è di $4N^2 d_k$ FLOP in avanti, mentre all'indietro è di $8N^2 d_k$
nella versione standard e di $10 N^2 d_k$ con FlashAttention: un quarto in più
sul passaggio all'indietro e un sesto in più sul totale.

Per l'addestramento di GPT-2 medium, passaggio in avanti e all'indietro insieme,
l'articolo riporta 75,2 GFLOP contro 66,6, cioè $+12{,}9\,\%$. Sono numeri
riportati, e la figura che li contiene non dice che cosa includa il conteggio.
L'aumento è minore del sesto calcolato sui soli prodotti fra matrici, e questo
fa pensare che il conteggio comprenda anche operazioni uguali nei due casi, che
ne diluiscono l'effetto. In cambio il traffico verso la HBM si riduce di circa
nove volte (4,4 contro 40,3 GB) e il tempo di quasi sei (7,3 contro 41,7 ms), e
l'articolo precisa che l'accelerazione arriva «even with the increased FLOPs due
to recomputation».

[FlashAttention accetta dunque più calcolo in cambio di meno
traffico]{.pt-matita}, come il *gradient checkpointing*, che ricalcola le
attivazioni invece di conservarle. Lo scambio conviene perché i FLOP in più sono
prodotti fra matrici, che i tensor core eseguono rapidamente, mentre i byte
risparmiati sono accessi alla HBM, la risorsa scarsa. Finché il kernel resta
limitato dalla memoria, il calcolo aggiunto richiede molto meno tempo del
traffico eliminato. Lo stesso scambio ricorre nel pipeline parallelism della
{doc}`sezione sul parallelismo distribuito <parallelismo-distribuito>` e in
{doc}`Mamba </StateSpaceModel/mamba>`.

L'articolo quantifica anche la riduzione del traffico verso la HBM: con
FlashAttention gli accessi sono $\Theta(N^2 d_k^2 / M_\text{chip})$, contro i
$\Theta(N d_k + N^2)$ dell'attenzione standard, dove $M_\text{chip}$ è, come
per il GEMM, la memoria veloce disponibile. Il traffico resta quadratico in
$N$, ma è diviso per un fattore dell'ordine di $M_\text{chip}/d_k^2$. Questo
fattore dà l'ordine di grandezza del guadagno, non il guadagno esatto, perché
le costanti nascoste nei $\Theta$ non valgono 1 e le tessere non occupano tutta
la memoria veloce.

In concreto, una A100 ha 164 KB di shared memory per SM (sui 192 KB di SRAM),
cioè poco più di ottantamila elementi in `float16`: con questi valori il
rapporto varrebbe circa 20 con $d_k = 64$ e 5 con $d_k = 128$. Nel discutere il
teorema, l'articolo assume un $M_\text{chip}$ di «around 100KB», circa tre
quinti della shared memory disponibile, e su GPT-2 medium ($d_k = 64$) misura
un traffico diviso per circa nove, che per un carico memory-bound è un guadagno
grande.

Il risultato vale per $d_k \le M_\text{chip} \le N d_k$, e in questo intervallo
non si può fare di meglio: l'articolo dimostra che nessun algoritmo di
attenzione esatta scende a $o(N^2 d_k^2 / M_\text{chip})$ accessi per tutti i
valori di $M_\text{chip}$ dell'intervallo. Si tratta di un limite inferiore che
vale sull'intervallo di dimensioni della memoria veloce, non per ogni singola
scheda.

La difficoltà tecnica sta nella softmax, che *non* opera elemento per elemento:
normalizza per righe, e la normalizzazione richiede in teoria di aver già visto
tutti i punteggi della riga. Scorrendo $\mathbf{K}$ a blocchi, invece, i
punteggi si vedono un pezzo alla volta, ed è qui che interviene la online
softmax.
`````

### La online softmax, con i numeri

La online softmax calcola le percentuali leggendo i punteggi a blocchi, senza
averli mai tutti a disposizione nello stesso momento, e dà comunque il risultato
esatto. Le bastano due numeri di riepilogo: $m$, il punteggio più alto visto
finora, e $l$, la somma accumulata. La {numref}`fig-flash-attention-blocchi`
mostra come i due numeri si aggiornano blocco dopo blocco, mentre le celle fuori
dalla finestra restano vuote.

```{figure} ../figures/flash-attention-blocchi.svg
:name: fig-flash-attention-blocchi
:alt: Una riga di otto punteggi divisa in quattro blocchi da due: una finestra scorre da sinistra a destra e in ogni istante mostra i numeri di un solo blocco, mentre fuori le celle restano vuote perché la matrice dei punteggi non viene mai scritta. Sotto, una tabella si riempie riga per riga con il massimo del blocco, il massimo corrente m, il fattore di riscalatura alfa, la somma corrente l e l'output accumulato O: quando arriva un massimo più grande alfa scende sotto 1 e l'accumulatore viene riscalato. Alla fine O diviso l coincide con la softmax calcolata in un colpo solo.
:width: 95%

Le due statistiche all'opera su una riga di otto punteggi letti a due a due. I
punteggi sono $1, 3, 2, 4, 1, 0, 5, 2$, e i value associati sono
$1, 4, 2, 5, 3, 0, 6, 2$. In alto c'è la finestra della memoria veloce: in ogni
istante contiene un solo blocchetto, e il resto della riga resta vuoto, perché
la matrice dei punteggi non viene mai scritta da nessuna parte. Sotto, una
tabella registra a ogni blocchetto il massimo ($m$, il punteggio più alto visto
finora), la somma ($l$) e il risultato che si sta accumulando ($\mathbf{o}$).
Quando arriva un punteggio più alto del massimo, cioè alla seconda e alla
quarta riga, il fattore $\alpha$ (qui $0{,}368$, perché il massimo sale di un
punto) riesprime rispetto al nuovo massimo ciò che era già stato accumulato.
Alla fine $\mathbf{o}$ diviso $l$ vale $5{,}257$, lo stesso numero che darebbe
il calcolo fatto in un colpo solo su tutti e otto i punteggi.
```

`````{tab} Elementare
Si comincia dal caso più semplice, il totale calcolato a rate. Devi dire quanto
pesa ogni sacco rispetto al peso totale di tutti i sacchi, ma sulla bilancia ne
stanno soltanto due alla volta. Tieni allora un foglietto su cui scrivi il
«totale finora». Pesi il primo mucchietto, 10 e 30, e il foglietto dice 40;
pesi il secondo, 20 e 40, e il foglietto dice 100. A quel punto dividi il peso
di ciascun sacco per 100 e ottieni le percentuali (10%, 30%, 20%, 40%), le
stesse che avresti ottenuto pesando tutti i sacchi in una volta sola. Non c'è
nessuna approssimazione: è la stessa somma, fatta a rate.

Nel calcolo vero, però, i foglietti sono due, e il secondo è la parte meno
ovvia. I punteggi infatti, prima di essere sommati, passano per un'operazione
che li ingigantisce. La regola è semplice: ogni punto in più moltiplica il peso
per 2,7 circa (è il numero $e$, che vale $2{,}718\ldots$, lo stesso della
softmax incontrata fra le {doc}`funzioni di attivazione
</RetiNeurali/funzioni-attivazione>`). Un punteggio più alto di due punti pesa
quindi $2{,}7 \times 2{,}7$, cioè più di sette volte tanto; uno più alto di
dieci punti pesa ventiduemila volte tanto. Già con punteggi moderatamente alti
si arriva a numeri troppo grandi perché il computer riesca a scriverli.

Il rimedio è quello delle classifiche: invece del punteggio assoluto si annota
la distanza dal primo, ad esempio «a tre punti dal record». Serve dunque un
secondo foglietto con il punteggio più alto visto finora, e ogni peso si misura
rispetto a quel record.

Se in un mucchietto compare un punteggio più alto del record, il totale
accumulato fino a quel momento, che era espresso rispetto al vecchio record, va
riespresso rispetto al nuovo. Qui torna utile la regola del «2,7 a punto»: se il
record sale di un punto, tutto ciò che è già stato messo da parte va diviso per
2,7, cioè moltiplicato per 0,37. Basta una sola moltiplicazione, poi si aggiorna
il foglietto e si prosegue.

Ad esempio, prendiamo quattro punteggi, 1, 3, 2, 4, letti a due a due. Nel primo
mucchietto il record è 3: l'1 sta due punti sotto e pesa 0,135 (cioè 1 diviso
due volte per 2,7), il 3 pesa 1, e il totale è 1,135.

Nel secondo mucchietto arriva il 4, e il record sale di un punto. Il totale
già messo da parte va allora moltiplicato per 0,368, cioè diviso per 2,7 come
prima, e 1,135 diventa 0,418. Poi si aggiungono i due punteggi nuovi, il 2, che
sta due punti sotto il record e pesa 0,135, e il 4, che pesa 1. [Il totale fa
1,553, lo stesso che si otterrebbe guardando i quattro punteggi tutti
insieme]{.pt-matita}. Sono i primi quattro punteggi della riga che scorre nella
{numref}`fig-flash-attention-blocchi`.

I punteggi, però, non servono per sé stessi, ma per stabilire le dosi di una
miscela: ogni sacco contiene una farina diversa, e alla fine si vuole che ogni
farina vi entri in proporzione al proprio peso. Anche la miscela si compone a
rate, un mucchietto alla volta, annotando le dosi rispetto al record del
momento. Quando il record sale, la conversione riguarda sia il totale sul
foglietto sia le dosi già annotate, che si moltiplicano anch'esse per 0,37.
Dopo l'ultimo mucchietto si divide la miscela per il totale, e il risultato
coincide con quello del calcolo fatto in un colpo solo.

Quando poi la rete ripercorre il calcolo all'indietro per imparare, dei due
foglietti ne basta uno: per ogni parola si conserva un solo numero, che
riassume insieme il record e il totale.
`````

`````{tab} Superiore
Svolgiamo a mano il calcolo su una riga di quattro punteggi
$\mathbf{s} = (1, 3, 2, 4)$, cioè i valori di
$\mathbf{Q}\mathbf{K}^\top/\sqrt{d_k}$ per una query confrontata con quattro
key. Il calcolo *in un colpo solo*, con la consueta stabilizzazione che
sottrae il massimo per evitare l'overflow degli esponenziali, dà

$$
m = \max(\mathbf{s}) = 4, \qquad
l = \sum_i e^{s_i - m} = e^{-3}+e^{-1}+e^{-2}+e^{0} \approx 1{,}553,
$$

da cui si ottengono i pesi della softmax
$(0{,}032,\ 0{,}237,\ 0{,}087,\ 0{,}644)$.

Rifacciamo ora il calcolo *a blocchi di due*, prima $[1,3]$ e poi $[2,4]$,
tenendo aggiornati $m$ e $l$:

- **Blocco 1** $[1,3]$:  $\ m_1 = 3$,  $\ l_1 = e^{1-3}+e^{3-3} = e^{-2}+1 \approx 1{,}135$.
- **Blocco 2** $[2,4]$:  il massimo del blocco è $4$, quindi $m_2 = \max(3,4) = 4$.
  Il vecchio totale va riscalato al nuovo massimo con il fattore di
  correzione $\alpha = e^{m_1 - m_2} = e^{-1} \approx 0{,}368$:

$$
l_2 = \alpha\, l_1 + \big(e^{2-4}+e^{4-4}\big)
    = 0{,}368 \cdot 1{,}135 + e^{-2}+1 \approx 1{,}553.
$$

[Il totale $l_2 \approx 1{,}553$ coincide con la somma calcolata in un colpo
solo]{.pt-matita}, per cui la online softmax produce gli stessi pesi.

In generale, quando arriva un nuovo blocco con massimo locale $\tilde m$, le
regole di aggiornamento sono

$$
\begin{aligned}
m^{\text{new}} &= \max(m, \tilde m), \\
l^{\text{new}} &= e^{\,m - m^{\text{new}}}\, l + \!\sum_{i \in \text{blocco}}\! e^{\,s_i - m^{\text{new}}}, \\
\mathbf{o}^{\text{new}} &= e^{\,m - m^{\text{new}}}\, \mathbf{o} + \!\sum_{i \in \text{blocco}}\! e^{\,s_i - m^{\text{new}}}\, \mathbf{v}_i,
\end{aligned}
$$

dove $\mathbf{o}$ è la riga di uscita accumulata, cioè la somma pesata dei
vettori $\mathbf{v}_i$, e il fattore $e^{\,m - m^{\text{new}}}$ corregge ciò che
era già stato sommato quando compare un massimo nuovo. Si parte da
$m = -\infty$, $l = 0$ e $\mathbf{o} = \mathbf{0}$, e alla fine si divide,
$\mathbf{o} \leftarrow \mathbf{o}/l$. Oltre all'accumulatore $\mathbf{o}$, lo
stato comprende soltanto due scalari per riga, e la matrice $N \times N$ non
viene mai scritta.

Per il passaggio all'indietro basta salvare un solo scalare che combina i due,
$L = m + \log l$, cioè il logaritmo della somma degli esponenziali
(*logsumexp*). Da questo scalare i pesi si ricostruiscono come
$P_{ij} = e^{S_{ij} - L_i}$, senza ricalcolare il massimo
{cite}`dao2023flashattention2`.

Una riga che finora ha incontrato solo punteggi mascherati, cioè posti a
$-\infty$ (da una maschera di riempimento o da una finestra locale), ha ancora
$m = -\infty$, e $m - m^{\text{new}}$ darebbe $-\infty - (-\infty)$, cioè NaN.
Per questo, in quel caso, i kernel usano 0 al posto del massimo. Con la maschera
causale, in cui ogni posizione vede soltanto sé stessa e quelle che la
precedono, i blocchi interamente mascherati si saltano invece del tutto, e il
lavoro quasi si dimezza.
`````

## Il guadagno e i suoi limiti

Con FlashAttention la memoria richiesta dall'attenzione cresce in proporzione
alla lunghezza del testo, invece che con il suo *quadrato*. Sui testi corti il
guadagno è modesto, ma aumenta con la lunghezza, ed è massimo proprio dove
l'attenzione standard esauriva la memoria della scheda o passava quasi tutto il
tempo a spostare la matrice $N \times N$.

Una versione successiva, **FlashAttention-2** {cite}`dao2023flashattention2`,
avvicina il kernel all'efficienza di un GEMM con tre modifiche. La prima rinvia
alla fine del ciclo sui blocchi la divisione per la somma $l$, e riduce così le
operazioni che i tensor core non accelerano. La seconda distribuisce su SM
diversi anche i blocchi di query della stessa testa (i modelli eseguono
l'attenzione in più copie parallele, dette *teste*): in questo modo anche pochi
testi lunghi, elaborati insieme, tengono occupata tutta la scheda. La terza,
dentro il blocco, divide il lavoro fra i warp per righe di query invece che per
colonne di key, ed elimina lo scambio di risultati parziali in shared memory.
Il risultato è un tempo grosso modo dimezzato rispetto alla prima versione.

FlashAttention risolve un problema ben preciso, ma è facile attribuirgli anche
i meriti di un'altra tecnica. La matrice dei punteggi viene costruita per intero
in due momenti: durante l'addestramento, e nella prima passata con cui il
modello legge la domanda ricevuta, detta *prefill*. In entrambi i casi il
vincolo è quella matrice, e FlashAttention lo elimina.

Mentre il modello *scrive* la risposta, invece, la matrice non esiste nemmeno:
si procede un token alla volta (è la fase di *decodifica*), e per ogni token
nuovo i confronti da fare formano una riga sola. In questa fase il problema è un
altro, la **KV cache**: le key e i value che l'attenzione ha già calcolato per i
token precedenti, conservati per non doverli ricalcolare a ogni token nuovo.
Vanno conservati entrambi, perché la key serve al confronto e il value alla
media pesata.

La KV cache cresce in proporzione alla lunghezza del testo, non al suo quadrato,
ma occupa comunque molta memoria. Lo mostra un modello reale, il più piccolo fra
quelli descritti nell'articolo su Llama 3, con otto miliardi di parametri
{cite}`grattafiori2024llama3`:

- 32 strati, ognuno con la propria cache;
- 32 teste di query ma solo 8 di key e value, perché gruppi di quattro teste
  condividono le stesse key e gli stessi value (*grouped-query attention*,
  GQA {cite}`ainslie2023gqa`), e la cache è già divisa per quattro;
- 128 numeri per testa, e 2 byte per numero.

Per ogni token si conservano key e value in ogni strato, cioè
$2 \times 32 \times 8 \times 128 \times 2 = 131\,072$ byte. Su un contesto di
centomila token sono 13 GB per una sola conversazione, su una scheda da 80 GB.

[FlashAttention non agisce sulla KV cache]{.pt-matita}: della cache si occupano
altre tecniche, descritte nella sezione sui {doc}`grandi modelli linguistici
</Transformers/llm>` e in quella su {doc}`prefill e decodifica
</MLOps/metriche-di-servizio>`. FlashAttention non riduce nemmeno il numero di
calcoli, che resta proporzionale al quadrato della lunghezza; di questo si
occupa il {doc}`capitolo sull'attenzione lineare </AttenzioneLineare/overview>`.

Il kernel che realizza questa idea è complicato: deve gestire gli indici, la
shared memory e i casi limite della **maschera causale**, la regola che
impedisce a ogni parola di vedere quelle che la seguono. Per questo, di norma,
non lo si scrive a mano. In PyTorch la funzione `scaled_dot_product_attention`
sceglie fra le implementazioni disponibili (i *backend*) quella adatta alla
scheda, che su GPU recenti, con dati in `float16` o `bfloat16`, è in genere
FlashAttention. Nell'esempio di codice la riga essenziale è quella che chiama la
funzione; le altre preparano i dati.

```{code-block} python
:class: pt-non-eseguibile

import torch
import torch.nn.functional as F

# Q, K, V: (batch, teste, N, d_k)
Q = torch.randn(2, 8, 4096, 64, device="cuda", dtype=torch.float16)
K = torch.randn_like(Q)
V = torch.randn_like(Q)

# PyTorch sceglie da sé il kernel: su GPU recenti, il backend FlashAttention.
# is_causal=True applica la maschera causale senza materializzarla.
O = F.scaled_dot_product_attention(Q, K, V, is_causal=True)
print(O.shape)  # torch.Size([2, 8, 4096, 64])
```

Capire l'idea che sta sotto quella chiamata serve a sapere *quando* e *perché*
FlashAttention è utile; l'implementazione resta compito di chi la mantiene
ottimizzata da una generazione di schede all'altra.

## La frontiera dei kernel veloci

FlashAttention porta all'estremo il principio comune alle tecniche di
ottimizzazione per GPU: chiedere i dati contigui invece che sparsi, portare una
tessera in shared memory e riusarla, eseguire tre operazioni con un solo
passaggio in memoria invece che con tre, e ora non scrivere affatto una matrice
che serviva solo come passaggio intermedio. Ogni tecnica aumenta le operazioni
eseguite per ogni byte spostato e tiene i dati vicino alle unità di calcolo.
Quando i byte non si possono ridurre ulteriormente, resta da trasferirli mentre
le unità di calcolo lavorano.

I kernel più veloci di oggi spingono queste idee ancora più avanti, in tre
direzioni.

`````{tab} Elementare
Le tre direzioni sono le tre regole di una catena di montaggio ben organizzata.

La prima regola è far arrivare i pezzi mentre si lavora. Nelle GPU degli ultimi
anni gli operai ordinano al magazzino i pezzi successivi e intanto continuano a
lavorare su quelli che hanno già sul banco. I pezzi nuovi arrivano direttamente
sul banco, senza passare per le loro mani, e quando i primi sono finiti il
materiale è già pronto. Sulle schede più recenti se ne occupa un carrello
automatico, che porta un intero carico con un solo ordine. Il trasporto dal
magazzino e il lavoro sul banco avvengono *nello stesso momento*, sovrapposti,
invece che uno dopo l'altro.

La seconda regola è usare macchine più potenti e pezzi più piccoli. Le macchine
sono i *tensor core*, i timbri della sezione sul GEMM, che a ogni generazione
stampano più tabelline per battito. I pezzi più piccoli sono i numeri scritti
con meno cifre binarie (dopo le sedici della mezza precisione sono arrivate le
otto, e sulle schede più recenti le quattro), che occupano meno spazio e
viaggiano più in fretta. Questo però ha una conseguenza: più le macchine sono
veloci, più è facile che restino ferme per mancanza di pezzi.

La terza regola è dare a ciascuno un ruolo fisso. Invece di far fare a ogni
squadra un po’ di tutto, alcune squadre si occupano *solo* di portare i pezzi e
altre *solo* del montaggio. Un operaio dedicato a un solo compito lo svolge
meglio di uno che passa di continuo da un lavoro all'altro: le macchine non
restano mai senza materiale, e nessuno dei due lavori si ferma ad aspettare
l'altro.

[Tutte e tre le regole servono a non lasciare il banco senza
pezzi]{.pt-matita}: la prima e la terza fanno arrivare i pezzi *mentre* si
lavora, la seconda ne fa stare di più in ogni viaggio.
`````

`````{tab} Superiore
Le direzioni sono tre: la prima e la terza *nascondono* il movimento dei dati
dietro il calcolo, la seconda alza il picco di calcolo e riduce i byte per
elemento.

- **Movimento asincrono dei dati.** Da Ampere (2020) la copia di tessere dalla
  HBM alla shared memory può avvenire senza passare dai registri e *in
  parallelo* al calcolo (`cp.async`, che CUDA espone come
  `cuda::memcpy_async`) {cite}`luo2024hopper`. Da Hopper in poi se ne occupa
  un'unità dedicata, il *Tensor Memory Accelerator* (TMA), con cui un solo
  thread sposta un'intera tessera, con fino a cinque dimensioni. Il kernel non
  aspetta i dati: lavora sulla tessera corrente mentre la successiva è già in
  arrivo.
- **Tensor core sempre più potenti e formati più stretti.** Le unità che
  eseguono i prodotti fra matrici aumentano il proprio throughput a ogni
  generazione (Hopper, poi Blackwell) e supportano formati numerici più
  compatti, **FP8** (8 bit) su Hopper {cite}`shah2024flashattention3` e FP4 su
  Blackwell. Rispetto a `float16` questi formati dimezzano o riducono a un
  quarto i byte da spostare, secondo la stessa logica della precisione mista
  descritta nella sezione {doc}`Prestazioni e scala </PyTorch/prestazioni>`.
  Più i tensor core sono veloci, però, più è facile che il kernel diventi
  memory-bound: il ginocchio del roofline si sposta a destra, e le prestazioni
  tornano a dipendere dai byte trasferiti.
- **Warp specialization.** Invece di far eseguire a ogni warp un po’ di tutto,
  si assegnano ai warp *ruoli* fissi: alcuni fanno solo da *producer* (caricano
  i dati dalla HBM), altri solo da *consumer* (calcolano sui tensor core). Con
  questa specializzazione le unità di calcolo restano sempre rifornite e i
  canali di memoria sempre occupati.

FlashAttention-3 {cite}`shah2024flashattention3`, scritta nel 2024 per le GPU
Hopper, segue tutte e tre le direzioni e vi aggiunge due tecniche proprie. La
prima alterna due gruppi di warp (*ping-pong*): mentre un gruppo esegue la
softmax, che i tensor core non accelerano, l'altro esegue i propri GEMM. La
seconda, in FP8, fa precedere la quantizzazione a blocchi da una rotazione
casuale (una trasformata di Hadamard con segni casuali, detta *incoherent
processing*), che disperde i valori anomali prima dell'arrotondamento.

L'algoritmo, la online softmax e gli accessi alla HBM restano quelli del 2022;
[cambia la quota del movimento dei dati che il calcolo riesce a
nascondere]{.pt-matita}. Una trattazione avanzata di queste tecniche, fino al
codice, si trova nel corso *Modern GPU Programming for MLSys* di mlc.ai.
`````

Tutte queste tecniche agiscono dentro una singola scheda: sul modo in cui la
scheda esegue il codice, sulla memoria che la rifornisce e sui due calcoli in
cui si concentra quasi tutta l'aritmetica di una rete, il prodotto fra matrici e
l'attenzione. Quando il modello non entra in una scheda sola, serve il
{doc}`parallelismo distribuito <parallelismo-distribuito>`.

`````{tab} Elementare
```{admonition} Da ricordare
:class: important
- Per confrontare ogni parola con ogni altra, l'attenzione costruisce una
  tabella con una riga e una colonna per ogni parola del testo: se le parole
  raddoppiano, la tabella diventa quattro volte più grande. Il tempo, però, non
  si perde nei conti, ma nei viaggi fra il magazzino lento e il tavolo di lavoro
  veloce.
- FlashAttention {cite}`dao2022flashattention` non scrive mai quella tabella:
  tiene ferma sul tavolo una manciata di parole e fa passare le altre a
  blocchetti, uno alla volta, buttando via ogni blocchetto appena usato. Il
  risultato è lo stesso di prima, a meno dell'ultima cifra, e non
  un'approssimazione.
- Il lavoro a blocchetti è possibile grazie alla online softmax, cioè alla
  pesata dei sacchi due alla volta con un foglietto per il totale finora. I
  foglietti in realtà sono due, il totale e il punteggio più alto visto fino a
  quel momento, e alla fine danno le stesse percentuali del calcolo fatto in un
  colpo solo.
- FlashAttention non fa meno conti del calcolo normale: in avanti ne fa
  altrettanti, e nel percorso all'indietro (quello in cui la rete impara dai
  propri errori) ne fa qualcuno in più, perché deve rifare i blocchetti che ha
  buttato via. È uno scambio voluto: si aggiunge un po’ di calcolo, che per una
  GPU è rapido, per risparmiare molti viaggi, che sono lenti.
- Con FlashAttention la memoria non cresce più con il quadrato della lunghezza
  del testo ma in proporzione a essa, e sui testi lunghi, dove prima la GPU si
  fermava per memoria esaurita, il guadagno è grande. Questo vale però solo
  mentre il modello *impara* e mentre *legge*. Mentre scrive la risposta il
  problema è un altro, la KV cache, il taccuino di ciò che ha già letto, e su
  quella FlashAttention non agisce. Una seconda versione, FlashAttention-2
  {cite}`dao2023flashattention2`, ripartisce ancora meglio il lavoro. In PyTorch
  basta chiamare `scaled_dot_product_attention`.
- Le tecniche dei kernel più veloci di oggi (i dati che arrivano dal magazzino
  *mentre* si lavora, macchine sempre più potenti che usano numeri più corti,
  operai con ruoli fissi fra chi porta i pezzi e chi li monta) servono tutte a
  non lasciare le unità di calcolo senza dati: o facendoli arrivare mentre si
  lavora, o facendone stare di più in ogni viaggio.
```
`````

`````{tab} Superiore
```{admonition} Da ricordare
:class: important
- L'attenzione materializza due matrici $N \times N$ ($\mathbf{S} =
  \mathbf{Q}\mathbf{K}^\top/\sqrt{d_k}$ e $\mathbf{P} =
  \text{softmax}(\mathbf{S})$), con $O(N^2)$ di memoria e di traffico verso la
  HBM. Il collo di bottiglia è la memoria, non i FLOP, e lo è senza eccezioni:
  anche i due prodotti fra matrici, dominati dal traffico della matrice
  $N \times N$ (scritta dal primo, letta dal secondo), hanno un'intensità di
  $\approx 63$ FLOP/byte, contro un ginocchio di 161 su A100. Nella forma
  standard nessuna parte è compute-bound.
- FlashAttention {cite}`dao2022flashattention` è IO-aware: grazie al tiling di
  $\mathbf{Q},\mathbf{K},\mathbf{V}$ in shared memory e alla online softmax,
  non scrive mai la matrice $N \times N$ in HBM. Il risultato è esatto, non
  approssimato.
- La online softmax normalizza i punteggi a blocchi. Oltre all'accumulatore,
  tiene due scalari di stato (il massimo corrente $m$ e la somma corrente $l$),
  e riscala ciò che ha già sommato quando compare un massimo nuovo: dà così gli
  stessi pesi del calcolo in un colpo solo. Per il backward basta salvare il
  logsumexp $L = m + \log l$.
- FlashAttention non riduce i FLOP: in avanti sono gli stessi, e nel backward
  sono $10N^2 d_k$ contro $8N^2 d_k$, perché $\mathbf{S}$ e $\mathbf{P}$ non
  vengono salvate e vanno ricalcolate ($+25\,\%$ sul backward; l'articolo
  riporta $+12{,}9\,\%$ sul totale). È lo stesso scambio di calcolo per traffico
  del *gradient checkpointing*, e conviene perché i FLOP in più sono prodotti
  fra matrici e i byte risparmiati sono accessi alla HBM.
- La memoria scende da $O(N^2)$ a $O(N)$, e le sequenze lunghe ottengono una
  forte accelerazione, in addestramento e in prefill. In
  decodifica il vincolo è un altro, la KV cache, lineare in $N$ ma pesante, e
  FlashAttention non agisce su di essa; né rende l'attenzione sub-quadratica nei
  FLOP, che è l'argomento del capitolo sull'attenzione lineare. FlashAttention-2
  {cite}`dao2023flashattention2` migliora ancora la ripartizione del lavoro. In
  PyTorch lo si usa attraverso `scaled_dot_product_attention`.
- Le tre direzioni della frontiera dei kernel veloci servono a due scopi:
  nascondere il movimento dei dati dietro il calcolo (copie asincrone da
  Ampere, TMA da Hopper, warp specialization) e ridurre i byte per elemento con
  formati più corti (FP8, FP4).
```
`````
