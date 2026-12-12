---
titolo_ricerca: "RetNet, RWKV e xLSTM: architetture lineari"
descrizione: "Tre modelli lineari apparsi tra il 2023 e il 2025 che sfidano il
  Transformer: la retention di RetNet, le RNN di RWKV e il ritorno dell'LSTM con
  xLSTM."
---
# Le architetture lineari: RetNet, RWKV, xLSTM

La somiglianza che si scompone, il gate e la delta rule sono singoli meccanismi.
RetNet, RWKV e xLSTM, apparse fra il 2023 e il 2025, li combinano in
architetture complete, addestrate come modelli linguistici per competere con il
Transformer sul suo stesso compito, la previsione della parola successiva su
testi lunghi. Le consideriamo insieme perché rappresentano tre scelte diverse a
partire dallo stesso schema. **RetNet**, nata dalla collaborazione fra un
laboratorio industriale e un'università, usa un decadimento fisso e una forma a
blocchi per i contesti lunghi. **RWKV**, cresciuta come progetto aperto di una
comunità, trasforma lo stato in una matrice e poi adotta la delta rule.
**xLSTM**, la LSTM riveduta da uno dei suoi inventori, introduce il gating
esponenziale e una cella con memoria matriciale che si addestra in parallelo.

Al di là delle differenze, lo schema è quasi sempre quello descritto in
{doc}`scrivere meglio nella memoria
</AttenzioneLineare/scrivere-nella-memoria>`: una memoria di dimensione fissa,
aggiornata una volta per ogni token. Durante l'addestramento la memoria si
riempie in parallelo e sfrutta tutte le unità di calcolo della scheda grafica,
come fa un Transformer. Quando il modello genera il testo, invece, la memoria si
consulta un token alla volta, con un costo che resta sempre uguale, come in una
rete ricorrente tradizionale. Le tre architetture differiscono soprattutto
nella **transizione di stato** (il fattore che decide come la memoria di ieri
sopravvive a oggi) e nell'ingegneria che rende il modello addestrabile su larga
scala. Fa eccezione la cella sLSTM di xLSTM, la cui ricorrenza non è lineare.

## RetNet: la retention e le sue tre forme

La prima architettura è stata proposta nel luglio 2023 da Sun e colleghi, di
Microsoft Research e dell'università Tsinghua {cite}`sun2023retnet`. Il suo
meccanismo si chiama **retention** («ritenzione»), e da lì viene il nome della
rete. È anche uno dei più semplici che si possano concepire: al posto della
softmax c'è un **decadimento esponenziale fisso**, cioè un fattore $\gamma$
compreso fra zero e uno che moltiplica il peso del passato una volta per ogni
token di distanza.

Nella forma parallela, che si usa durante l'addestramento, ogni coppia di token
si confronta ancora come nell'attenzione, con il punteggio
$\mathbf{q}_i^\top\mathbf{k}_j$, che però non passa per la softmax ma si
moltiplica per $\gamma^{\,i-j}$. Questo fattore dipende dalla distanza fra i
due token e mai dal loro contenuto, e per questo sbiadisce allo stesso modo una
data e un intercalare.

L'aspetto più interessante di RetNet è che [lo stesso calcolo si può eseguire in
tre forme equivalenti]{.pt-matita}: tutte danno lo stesso risultato, ma ciascuna
conviene in una situazione diversa ({numref}`fig-tre-forme-retention`).

```{figure} ../figures/tre-forme-retention.svg
:name: fig-tre-forme-retention
:alt: Tre pannelli affiancati calcolano la stessa somma pesata dei voti 6, 7 e 8, con il passato che si dimezza a ogni passo. A sinistra, «tutto insieme», la forma parallela: un triangolo di sei caselle di pesi, una colonna per voto e una riga per momento, che dà i totali 6, 10 e 13. Al centro, «uno alla volta», la forma ricorrente: tre riquadri in colonna con i soli totali 6, 10 e 13, uniti da frecce che dicono di moltiplicare per 0,5 e di sommare il voto nuovo. A destra, «a blocchi», la forma chunkwise: due riquadri tratteggiati, nel primo un triangolo di tre caselle che dà 6 e 10, nel secondo una casella sola che dà 13, e fra i due una freccia che porta il riporto sbiadito una volta. In fondo, la riga che dice che il totale è 13 in tutti e tre i casi e che per strada tornano gli stessi totali intermedi, 6 e 10.
:width: 100%

Le tre forme della retention sugli stessi tre voti, con il passato che
si dimezza a ogni passo. Tutte e tre arrivano a 13, e per strada danno gli
stessi totali intermedi, 6 e 10: a cambiare è la forma del lavoro. A sinistra
il triangolo ha una casella per ogni coppia di momenti, quindi cresce con il
quadrato della lunghezza; al centro resta un numero solo per volta; a destra il
triangolo torna, ma soltanto dentro un blocco, e da un blocco all'altro passa
il riporto.
```

`````{tab} Elementare

A giugno un professore tira le somme dell'anno, e le interrogazioni di maggio
pesano più di quelle di ottobre. Ogni interrogazione ha due elementi, il voto e
la materia. Se oggi si parla di storia, l'interrogazione di storia conta più di
quella di ginnastica, e su questo punto RetNet non cambia niente rispetto
all'attenzione. Ciò che cambia è il peso della distanza, che dipende soltanto da
quanto tempo è passato.

Il professore può fare i conti in tre modi, e il totale che ottiene è sempre lo
stesso. Un solo totale, però, non gli basta: ne vuole uno dopo ogni
interrogazione, per sapere com'era la situazione dello studente a ottobre, a
novembre, a dicembre.

Nel primo modo, tutto insieme, il professore apre sul tavolo le pagine
dell'intero anno e riempie una tabella con una riga per ogni momento dell'anno e
una colonna per ogni voto; in ogni casella scrive il peso che quel voto ha in
quel momento. Se ha un foglio di calcolo che esegue molte moltiplicazioni in
parallelo, questa è la strada più rapida, finché le pagine stanno tutte sul
tavolo. È anche la forma con cui si addestra il modello.

Il limite di questo modo è la tabella: se la durata dell'anno raddoppia, le sue
caselle quadruplicano, e si ricade nella tabella grande da cui l'attenzione
lineare si era liberata.

Nel secondo modo, uno alla volta, il professore tiene un solo numero, scritto a
matita in fondo alla pagina. Dopo ogni interrogazione sbiadisce un po’ il numero
vecchio e gli somma il voto nuovo. Non riapre nessuna pagina, e per ogni
interrogazione compie gli stessi due gesti, per la prima come per la centesima.
È il modo adatto quando i voti arrivano uno alla volta, uno oggi e uno domani,
come le parole di un modello che scrive un testo una parola dopo l'altra.

Nel terzo modo, a blocchi, il professore fa i conti di un mese alla volta sul
tavolo, e passa il totale al mese successivo dopo averlo sbiadito, come il
numero a matita. Questo modo serve perché su un anno intero gli altri due hanno
ciascuno un difetto. Il primo richiede la tabella grande. Il secondo procede per
forza un passo alla volta, perché nessuna interrogazione si può conteggiare
prima di quella del giorno precedente, e anche mille aiutanti resterebbero quasi
tutti a guardare.

Dentro un mese il professore lavora con le pagine aperte e ricava lì i totali
intermedi; la tabella del mese resta piccola, perché un mese è breve. Da un mese
all'altro passa un solo numero. In questo modo si conserva la velocità della
tabella senza doverla costruire per l'anno intero, ed è così che si trattano i
testi lunghissimi.

Che il totale sia lo stesso nei tre modi si può controllare con un esempio. Lo
studente prende tre voti, in quest'ordine: $6$, $7$ e $8$; a ogni passo il peso
del passato si dimezza.

- Tutto insieme: la tabella ha una riga per ogni momento. L'ultima riga dà
  $0{,}25\times 6 + 0{,}5\times 7 + 8 = 13$, e le due righe precedenti danno i
  totali di ottobre e di novembre, $6$ e $0{,}5\times 6 + 7 = 10$.
- Uno alla volta: il professore parte da $6$; quando arriva il $7$ calcola
  $0{,}5\times 6 + 7 = 10$; quando arriva l’$8$ calcola $0{,}5\times 10 + 8 =
  13$. Ottiene gli stessi tre totali, ma tenendo in mano un solo numero per
  volta.
- A blocchi, con blocchi di due voti: dentro il primo blocco il professore
  lavora con le pagine aperte, quindi calcola i due totali in un colpo solo,
  senza che il secondo debba aspettare il primo: $6$ e $7 + 0{,}5\times 6 = 10$.
  Il blocco successivo riparte da quel $10$ e vi aggiunge il terzo voto:
  $0{,}5\times 10 + 8 = 13$.

Il totale finale è tredici in tutti e tre i modi.

In realtà il professore tiene parecchi numeri a matita affiancati, ciascuno con
un proprio ritmo di sbiadimento. In uno il passato si dimezza a ogni
interrogazione, e contano quasi soltanto le ultime due; in un altro il passato
sbiadisce così lentamente che a giugno pesa ancora settembre. Insieme, questi
numeri dicono sia come sta lo studente adesso sia com'è andato l'intero anno, e
il modello li legge tutti.

`````

`````{tab} Superiore

Sia $\mathbf{S}_t \in \mathbb{R}^{d\times d}$ lo stato, una memoria «chiave
$\to$ valore», e siano $\mathbf{q}_t, \mathbf{k}_t, \mathbf{v}_t$ la query, la
chiave e il valore del token $t$. Le tre forme della retention sono le seguenti.

**Parallela** (addestramento). Il calcolo è quello dell'attenzione, senza la
softmax:

$$
\text{Retention}(\mathbf{X}) = \big(\mathbf{Q} \mathbf{K}^\top \odot \mathbf{D}\big)\,\mathbf{V},
\qquad
D_{ij} =
\begin{cases}
\gamma^{\,i-j} & i \ge j \\[2pt]
0 & i < j
\end{cases}
$$

dove $\mathbf{Q}, \mathbf{K}, \mathbf{V}$ sono le matrici di query, chiavi e
valori, $\odot$ è il prodotto elemento per elemento e $\mathbf{D}$ è una
**maschera causale con decadimento**. La maschera sostituisce la softmax con un
peso $\gamma^{\,i-j}$ per ogni coppia di posizioni $(i,j)$; il peso dipende
*solo* dalla distanza $i-j$ e decresce in modo esponenziale ($0 < \gamma < 1$).
Si noti che i pesi non sommano a uno: le uniche normalizzazioni sono la
normalizzazione di gruppo e le tre riscalature dei punteggi che l'articolo
aggiunge alla forma essenziale. Il costo è $O(n^2 d)$, come per l'attenzione, ma
tutte le posizioni si calcolano insieme.

Questa è la forma essenziale della retention. L'articolo le affianca due
elementi che non modificano il ragionamento. Il primo è una rotazione di fase
(*xPos*), che si combina con il decadimento e funziona da codifica posizionale
relativa: il decadimento completo diventa allora un numero complesso, il cui
modulo $\gamma$ fa dimenticare e la cui fase $\theta$ codifica la posizione. Il
secondo è un gruppo di tre riscalature dei punteggi, che servono a mantenere i
calcoli in un intervallo numerico sicuro. Le riscalature, come dichiarano gli
autori, non modificano l'uscita, perché ogni testa passa poi per una
normalizzazione di gruppo, che è insensibile a un fattore comune. L'equivalenza
fra le tre forme, inoltre, resta esatta anche senza questi due elementi.

**Ricorrente** (inferenza, con costo costante rispetto alla lunghezza: $O(d^2)$
per token, come per l'attenzione lineare). La stessa funzione si scrive come una
RNN a stato matriciale:

$$
\mathbf{S}_t = \gamma\, \mathbf{S}_{t-1} + \mathbf{v}_t\, \mathbf{k}_t^\top,
\qquad
\mathbf{o}_t = \mathbf{S}_t\, \mathbf{q}_t,
$$

dove $\gamma$ è il fattore di decadimento e $\mathbf{v}_t \mathbf{k}_t^\top$ è
la nuova coppia scritta in memoria. Per ogni token basta aggiornare una memoria
di dimensione fissa, senza una cache che cresce con la lunghezza.

**A blocchi** (contesto lungo). La sequenza si divide in blocchi di $B$ token.
Per il blocco $c$, siano $\mathbf{Q}_c, \mathbf{K}_c, \mathbf{V}_c \in
\mathbb{R}^{B\times d}$ le sue righe e $\mathbf{S}_{c-1}$ lo stato alla fine del
blocco precedente; allora

$$
\mathbf{O}_c = \big(\mathbf{Q}_c \mathbf{K}_c^\top \odot \mathbf{D}\big)\mathbf{V}_c + \boldsymbol{\Xi}\,\mathbf{Q}_c\,\mathbf{S}_{c-1}^\top,
\qquad
\mathbf{S}_c = \gamma^{B}\,\mathbf{S}_{c-1} + \mathbf{V}_c^\top \mathbf{Z}\,\mathbf{K}_c ,
$$

dove $\mathbf{D}$ è la maschera con decadimento della forma parallela, ristretta
al blocco ($B \times B$); $\boldsymbol{\Xi} = \operatorname{Diag}(\gamma^{1},
\dots, \gamma^{B})$ attenua lo stato ereditato secondo la posizione nel blocco,
e $\mathbf{Z} = \operatorname{Diag}(\gamma^{B-1}, \dots, \gamma^{0})$ attenua
ogni scrittura secondo quanto manca alla fine del blocco. Nella prima equazione
il primo addendo è la forma parallela dentro il blocco e il secondo è la lettura
dello stato ereditato; la seconda equazione è la ricorrenza fra blocchi.

Il costo di un blocco è $O(B^2 d)$ per la parte parallela e $O(B d^2)$ per la
lettura e l'aggiornamento dello stato. In tutto il costo è $O(nBd + nd^2)$,
lineare in $n$, e ogni calcolo si scrive come un prodotto di matrici. In
particolare, con $B = 1$ si ritrova la ricorrenza pura e con $B = n$ la forma
parallela.

Un'ultima caratteristica distingue RetNet: la retention è **multi-scala**. Ogni
testa usa un $\gamma$ diverso: una testa con un valore vicino a $1$ ricorda a
lungo, una con un valore più piccolo dimentica in fretta. In questo modo
l'insieme delle teste copre orizzonti temporali di durata diversa, dal contesto
immediato a quello lontano.

`````


RetNet occupa il primo dei tre gradini dello sbiadimento descritti in
{doc}`scrivere meglio nella memoria
</AttenzioneLineare/scrivere-nella-memoria>`: il ritmo con cui la memoria decade
è fissato in fase di progetto, ed è uguale per ogni token e, all'interno di una
stessa testa, per ogni componente dello stato. È la forma più grossolana di
oblio, efficace e a costo nullo ma insensibile al contenuto. Gli altri due
gradini eliminano questo limite. Mamba-2 ricalcola il ritmo a ogni token, in
base al token che sta leggendo; GLA (*gated linear attention*), oltre a
ricalcolarlo, lo differenzia canale per canale.

## RWKV: reinventare le RNN

La seconda architettura non nasce in un laboratorio: RWKV è un progetto aperto,
guidato da Bo Peng e sviluppato pubblicamente da una comunità di ricercatori
indipendenti. Il titolo del primo articolo ne dichiara l'obiettivo:
*«Reinventing RNNs for the Transformer Era»*, cioè reinventare le reti
ricorrenti per l'epoca dei Transformer {cite}`peng2023rwkv`.

Come un blocco Transformer, un blocco RWKV alterna due sottostrati. Il
**time-mixing** («mescolamento nel tempo») prende il posto dell'attenzione:
combina l'informazione dei diversi token attraverso una memoria che si aggiorna
token per token. Il **channel-mixing** corrisponde alla rete *feed-forward*:
opera su ogni token separatamente e ne rimescola i *canali*, cioè le componenti
del vettore di numeri che lo rappresenta.

Entrambi i sottostrati cominciano con un **token-shift**: il loro ingresso è una
combinazione, canale per canale e con pesi appresi, del token corrente e del
precedente. In formula,
$\mathbf{x}'_t = \boldsymbol{\mu}\odot\mathbf{x}_t +
(1-\boldsymbol{\mu})\odot\mathbf{x}_{t-1}$. Il token-shift richiede pochissimi
parametri (qualche vettore di pesi) e dà alla rete un accesso diretto al passo
precedente.

`````{tab} Elementare

Perché servano tutti e due i sottostrati si capisce provando a toglierne uno.
Senza il mescolamento fra le parole, la frase resterebbe un elenco di parole che
non si parlano. Senza il mescolamento dei numeri di ciascuna parola, il modello
saprebbe chi parla con chi, ma capirebbe poco di ciascuna parola. I due
mescolamenti si alternano per tutta l'altezza della rete, con la stessa
divisione del lavoro dei Transformer. Qui ci interessa il mescolamento fra le
parole, perché è lì che si trova la memoria di dimensione fissa.

Il nome RWKV elenca i quattro ingredienti del mescolamento fra le parole:
*Receptance*, *Weight*, *Key*, *Value*. Gli ultimi tre sono già noti: il peso
che sbiadisce, l'etichetta e l'informazione. La *receptance* è un
rubinetto d'uscita, che decide quanta parte della risposta della memoria passa
davvero al resto della rete.

Per vedere all'opera il peso che sbiadisce, torniamo ai voti dello studente. In
RWKV il peso di un voto dipende da due fattori. Il primo è la distanza: il voto
di ieri conta per intero, quello del giorno prima conta la metà. Il secondo è
l'importanza, che il voto riceve il giorno in cui viene preso e che poi non
cambia più: un compito in classe conta più di un'interrogazione di recupero.
Rispetto al professore di RetNet manca la domanda di oggi, cioè la materia di
cui si parla adesso. In RetNet ogni voto si rileggeva alla luce di quella
materia; in RWKV nessuna materia del giorno decide quale voto conti di più.

RWKV aggiunge poi due accorgimenti. Il primo è che divide la somma pesata per
il totale dei pesi, così che il risultato sia una media, cioè ancora un voto, e
non una somma che cresce con gli anni. Il secondo riguarda il voto di oggi: lo
sbiadimento parte da ieri, e a questo voto RWKV assegna un peso deciso a parte,
per esempio il doppio del peso di ieri, in modo che il presente non venga
trattato come un voto vecchio.

Prendiamo i voti $6$, $7$ e $8$, ottenuti nell'ordine l'altro ieri, ieri e
oggi, tutti della stessa importanza. I loro pesi sono $0{,}5$, $1$ e $2$: il
voto di ieri conta per intero, quello del giorno prima la metà, quello di oggi
il doppio. La somma pesata vale $0{,}5\times 6 + 1\times 7 + 2\times 8 = 26$.
I pesi, sommati, danno $3{,}5$, e il risultato è $26$ diviso $3{,}5$,
cioè circa $7{,}43$: di nuovo un voto. Senza la divisione il risultato
resterebbe $26$, che non è un voto.

Il nome RWKV indica una famiglia di modelli che è cambiata più volte, e ogni
versione porta il suo numero. Le versioni che interessano qui sono
quattro. RWKV-4 (2023), la prima descritta in un articolo, non usa ancora un
foglio a righe e colonne, ma una fila di numeri che sbiadiscono con ritmi
fissati una volta per tutte. RWKV-5 (2024) sostituisce quella fila con il foglio
a righe e colonne della rubrica. RWKV-6 ricalcola quei ritmi a ogni parola, zona
per zona, come GLA.

RWKV-7 (2025), prima di scrivere, corregge ciò che è già scritto, come si faceva
nella rubrica di Mario. In più ha una libertà che lì non c'era: la correzione
può superare la misura giusta, e allora la voce vecchia non si limita a sparire,
ma si ribalta dall'altra parte, come il $7$ che diventava $13$ quando
l'etichetta era scritta col pennarello. Nella rubrica era un difetto; qui, se
dosato, è utile, perché [con quel ribaltamento la memoria riesce a seguire una
situazione che cambia di continuo]{.pt-matita}. Un esempio è sapere chi ha la
palla dopo venti passaggi: ogni passaggio non aggiunge un'informazione, ma
sostituisce quella precedente.

Nei modelli che gli autori hanno rilasciato, però, il ribaltamento è permesso
solo in parte, per mantenere stabile l'addestramento, mentre le loro
dimostrazioni su questa capacità valgono per la versione che lo permette del
tutto.

`````

`````{tab} Superiore

Nella versione del primo articolo, la **RWKV-4**, il nucleo del time-mixing è
l'operatore **WKV**, una forma di attenzione lineare con decadimento. Per un
singolo canale si ha

$$
\text{wkv}_t =
\frac{\displaystyle\sum_{i<t} e^{-(t-1-i)\,w + k_i}\, v_i \;+\; e^{\,u + k_t}\, v_t}
     {\displaystyle\sum_{i<t} e^{-(t-1-i)\,w + k_i} \;+\; e^{\,u + k_t}} ,
$$

dove $k_i$ e $v_i$ sono la chiave e il valore alla posizione $i$, e $w \ge 0$ è
il decadimento del canale: il peso di un token decresce come $e^{-(t-1-i)w}$ al
crescere della distanza, e nel caso limite $w = 0$ il canale non dimentica.
Infine $u$ è un peso appreso a parte per il token corrente (il *bonus*
dell'articolo), che prende il posto del decadimento: il decadimento parte
infatti dal più recente dei token passati, $i = t-1$, che ha già esponente
nullo.

La frazione è la classica media pesata, e il denominatore è il normalizzatore,
cioè la somma dei pesi. La presenza di un normalizzatore avvicina RWKV-4 alla
formulazione di Katharopoulos e la separa dalla famiglia senza normalizzatore di
GLA e DeltaNet; ma il normalizzatore di Katharopoulos dipende dalla query,
mentre quello di WKV no. In RWKV-4 il decadimento $w$ è appreso ma fisso, uno
per canale, e non dipende dall'input: la transizione di stato è dunque un
decadimento diagonale data-indipendente.

Si noti che in RWKV-4 lo stato è un vettore per canale e la scrittura avviene
elemento per elemento, senza prodotto esterno. Nella formula non compare nessuna
query, perché questa versione non ne usa: la *receptance* $r$ è un gate
d'uscita, non un termine di affinità. Il prodotto esterno compare con la v5.

L'architettura si è poi evoluta in due tappe. **RWKV-5/6**, con i nomi in codice
*Eagle* e *Finch* {cite}`peng2024eagle`, trasforma lo stato da vettore in
matrice, una per testa, come $\mathbf{S}_t$ nelle formule di RetNet; con Finch,
cioè con RWKV-6, il decadimento diventa anche **data-dipendente**. Il fattore
di oblio è calcolato a partire dall'input: è la stessa scelta della GLA, a cui
gli autori dichiarano di essere arrivati in modo indipendente e nello stesso
periodo.

**RWKV-7**, nome in codice *Goose* {cite}`peng2025rwkv7`, compie il passo più
netto: adotta una **delta rule generalizzata**, nella quale lo stato evolve così
(trasposto nella convenzione $\mathbf{S} = \sum_i
\mathbf{v}_i\mathbf{k}_i^\top$)

$$
\mathbf{S}_t = \mathbf{S}_{t-1}\,\big(\operatorname{Diag}(\mathbf{w}_t) - \hat{\boldsymbol{\kappa}}_t\,(\mathbf{a}_t \odot \hat{\boldsymbol{\kappa}}_t)^\top\big) + \mathbf{v}_t\, \tilde{\mathbf{k}}_t^\top ,
$$

dove $\mathbf{w}_t$ è un decadimento vettoriale, con un valore per canale
(l'erede del gate diagonale di Finch). Poiché qui moltiplica lo stato, va
interpretato al contrario del $w$ della v4: un valore vicino a $1$ conserva,
uno vicino a $0$ dimentica. Il vettore $\hat{\boldsymbol{\kappa}}_t$ è una
chiave di *rimozione*, normalizzata e disaccoppiata dalla chiave di scrittura
$\tilde{\mathbf{k}}_t$, e $\mathbf{a}_t$ è un tasso di apprendimento appreso in
contesto, anch'esso canale per canale.

La transizione di stato è dunque un decadimento diagonale più una correzione di
rango uno, e la tabella delle ricorrenze non contiene una riga di questa forma:
il Gated DeltaNet della tabella attenua lo stato con uno *scalare*, mentre qui
il fattore è un vettore, con un valore per canale. In altri termini, RWKV-7
conserva il gating per canale della GLA e vi aggiunge la correzione, invece di
sostituire l'uno con l'altra; gli autori sottolineano questa differenza rispetto
ai lavori precedenti.

La capacità nuova di questa versione, però, non viene dal gate per canale, e
nemmeno dalla sola correzione di rango uno, che DeltaNet possiede già: [viene
dal segno degli autovalori]{.pt-matita}. In DeltaNet, con chiavi di norma
unitaria, $\mathbf{I} - \beta_t \mathbf{k}_t\mathbf{k}_t^\top$ è una
trasformazione di Householder *generalizzata* con $\beta_t \in (0,1)$: un
autovalore vale $1-\beta_t \in (0,1)$, gli altri valgono $1$, e un autovalore
negativo non compare mai (la riflessione vera, con autovalore $-1$, si avrebbe
solo per $\beta_t = 2$). Grazzi e colleghi dimostrano che una ricorrenza lineare
a precisione finita, le cui transizioni hanno solo autovalori positivi, non
risolve nemmeno il problema della parità, mentre con autovalori in $[-1,1]$ lo
risolve {cite}`grazzi2025unlocking`. In RWKV-7 la transizione è

$$
\operatorname{Diag}(\mathbf{w}_t) - c\,\hat{\boldsymbol{\kappa}}_t(\mathbf{a}_t\odot\hat{\boldsymbol{\kappa}}_t)^\top ,
$$

con $c = 1$ nei modelli rilasciati. Questa matrice ha tutti gli autovalori in
$(-1,1)$, e al più uno di essi è negativo. Per la stabilità dell'addestramento,
però, quei modelli limitano il decadimento a
$\mathbf{w}_t \in (e^{-e^{-1/2}}, 1) \approx (0{,}545;\, 1)$, e con questo
limite l'autovalore negativo non scende sotto
$e^{-e^{-1/2}} - 1 \approx -0{,}455$. Il segno meno permette allo stato di
*tenere traccia* di ciò che cambia, invece di limitarsi ad attenuarsi.

Da qui viene la capacità di *state tracking* di RWKV-7, cioè di seguire lo
stato di un automa a stati finiti mentre legge i simboli (ad esempio la parità
di una sequenza di bit, o la composizione di permutazioni), che le versioni
precedenti non avevano. Gli autori dimostrano che un solo strato basta per
un problema $\mathsf{NC}^1$-completo (comporre gli scambi fra cinque elementi),
e che quattro strati bastano per riconoscere qualunque linguaggio regolare. Un
linguaggio regolare è un insieme di stringhe che un automa a stati finiti sa
riconoscere: sono i linguaggi delle {doc}`espressioni regolari
</NaturalLanguageProcessing/strumenti-classici>`. In entrambi i casi
l'addestramento resta parallelo {cite}`peng2025rwkv7`.

Le loro costruzioni, però, usano $c = 2$ e $\mathbf{w}_t = \mathbf{1}$, valori
per i quali lo scambio di due componenti dello stato ha autovalore $-1$, e si
estendono a $c = 1$ dimezzando $\mathbf{w}_t$: valgono per l'architettura
senza il limite sul decadimento, e non per i modelli rilasciati.

Sotto la congettura $\mathsf{TC}^0 \neq \mathsf{NC}^1$ ($\mathsf{NC}^1$ è la
classe dei circuiti di profondità logaritmica con porte a due ingressi), queste
capacità superano quelle di un Transformer a profondità fissa, a precisione
logaritmica nella lunghezza e senza passi intermedi generati. In queste ipotesi,
infatti, un tale Transformer calcola solo funzioni in $\mathsf{TC}^0$, la classe
dei circuiti di profondità costante e dimensione polinomiale con porte di soglia
a ventaglio illimitato {cite}`merrill2023parallelism`.

Lo stesso limite vale per gli SSM con transizione diagonale, come Mamba
{cite}`merrill2024illusion`, ed è per questo che la transizione non diagonale di
RWKV-7 è importante. Con precisione arbitraria e passi di decodifica illimitati
il quadro cambia, come spiega la sezione sulle {doc}`tendenze e i limiti dei
Transformer </Transformers/tendenzefuture>`.

`````

RWKV ha anche una storia particolare, in un campo dominato dai grandi
laboratori. RWKV-4 è stata addestrata fino a 14 miliardi di parametri: quando
l'articolo è uscito, nel 2023, era la più grande rete ricorrente *densa* (che
usa tutti i propri parametri a ogni token) mai addestrata {cite}`peng2023rwkv`.
Con l'articolo su RWKV-7 gli autori rilasciano sette modelli a pesi aperti, cioè
scaricabili e riutilizzabili da chiunque, fino a 2,9 miliardi di parametri, con
licenza Apache 2.0 {cite}`peng2025rwkv7`. Un'architettura competitiva, dunque,
può nascere anche fuori dall'industria; due aziende, però, hanno fornito i
computer su cui addestrare i modelli, come dichiarano i ringraziamenti
dell'articolo.

## xLSTM: il ritorno di Hochreiter

La terza architettura è un ritorno al passato. La LSTM dei {doc}`modelli di
sequenza </NaturalLanguageProcessing/modelli-sequenza>`
{cite}`hochreiter1997long` è una cella che conserva una memoria e la controlla
con alcuni cancelli, i *gate*. Negli anni Novanta la LSTM risolse un problema
che sembrava senza via d'uscita: su una sequenza lunga una rete ricorrente
smetteva di imparare (il problema del gradiente che svanisce). Dal
2013 al 2017 circa è stata poi, insieme alla GRU, l'architettura di riferimento
per le sequenze.

In origine i gate erano due: uno per far entrare l'informazione (*input*) e uno
per farla uscire (*output*). Il terzo, che lascia sbiadire la memoria vecchia
(*forget*), arriva nel 2000 con Gers, Schmidhuber e Cummins
{cite}`gers2000learning`, e completa la forma a tre gate che oggi tutti chiamano
LSTM.

Nel 2024 uno dei due inventori della LSTM, Sepp Hochreiter, torna sulla propria
creazione per aggiornarla all'epoca dei Transformer. Il risultato è xLSTM, di
Beck e colleghi, presentato a NeurIPS 2024 {cite}`beck2024xlstm`.

Che cosa mancava alla LSTM per reggere il confronto con i Transformer? Secondo
gli autori, tre cose. La prima è la possibilità di rivedere in modo più netto le
decisioni sulla memoria, con cancelli che si possono aprire senza un limite
superiore, invece di fermarsi sempre un po’ prima dell'apertura completa: negli
articoli questa soluzione si chiama *gating esponenziale*. La seconda è una
memoria più capiente. In una cella sola l'informazione deve essere compressa in
un numero, e da qui nasce il passaggio da una memoria *scalare* a una
*matriciale*, cioè a una griglia di numeri. La terza è la
possibilità di riempire la memoria tutta insieme, che nella vecchia LSTM
mancava, perché i collegamenti da stato a stato costringono a calcolare uno
stato dopo l'altro. Per rispondere a queste esigenze xLSTM propone due tipi di
blocco.

`````{tab} Elementare

La vecchia LSTM è come una bottega con un unico scaffale. Per ogni articolo che
arriva, il magazziniere fissa tre quote, ciascuna compresa fra zero e uno:
quanta parte della merce vecchia tenere, quanta parte dell'articolo nuovo far
entrare e quanta parte di ciò che c'è sullo scaffale mostrare al cliente. Una
quota pari a uno vuol dire prendere tutto, e più di tutto non si può prendere.
Supponi che arrivi un articolo che conta più dei mille precedenti messi insieme:
per farlo entrare il magazziniere può fare un solo gesto. La quota d'ingresso
era già quasi a uno, lui la porta a uno, e l'articolo ottiene appena un po’ di
spazio in più degli altri.

Nella bottega **sLSTM**, la prima delle due nuove, lo scaffale resta uno solo e
cambiano le quote: quella d'ingresso non ha più un tetto, e può valere dieci,
cento, mille. Così l'articolo che conta più di tutti ottiene lo spazio che
merita, e ciò che stava sullo scaffale fino a ieri finisce sommerso sotto
l'articolo di oggi.

Togliere il tetto, però, crea due problemi. Il primo è che, con quote così
grandi, i numeri che il magazziniere annota crescono in fretta e diventano
troppo grandi perché il computer riesca a scriverli: una quota senza tetto può
arrivare a un uno seguito da quaranta zeri. La soluzione è annotare tutto in
rapporto alla quota più grande ancora in gioco, come chi, invece di scrivere
cifre enormi, scrive «metà della più grande», «un decimo della più grande»: i
rapporti non cambiano, e i numeri da scrivere restano piccoli.

Il secondo problema riguarda la risposta al cliente: con quote senza tetto, ciò
che sta sullo scaffale può crescere a dismisura, e consegnarlo così com'è
darebbe una risposta troppo grande. Il magazziniere, allora, prende tutto ciò
che ha accumulato sullo scaffale e lo divide per la quantità di merce che vi ha
fatto entrare, come si fa con la media dei voti, e consegna quella media. In
questo modo la risposta resta grande quanto un singolo articolo, anche dopo
mille articoli e con quote altissime.

Nella bottega **mLSTM**, la seconda e la più importante in pratica, lo scaffale
lascia il posto a un archivio a griglia: è di nuovo la rubrica di Mario, con un
numero fisso di caselle e non un cassetto per ogni etichetta. Il cliente non
guarda un unico ripiano, ma chiede l'informazione legata a un'etichetta, e
riceve un miscuglio in cui pesa soprattutto l'informazione scritta sotto
l'etichetta più somigliante. Il magazziniere, inoltre, decide articolo per
articolo quanto far sbiadire la merce vecchia, in base all'articolo che ha in
mano in quel momento, come faceva Mamba-2.

La bottega mLSTM acquista anche un'altra proprietà, indipendente dalla capienza.
Le quote dipendono solo dall'articolo che si ha in mano, e per fissarle non
serve sapere in che stato sia l'archivio in quel momento. Per questo nessun
addetto deve aspettare che un collega abbia finito, e mille addetti possono
sistemare mille articoli contemporaneamente.

Nella bottega sLSTM questo non è possibile. Lì, per fissare le quote, il
magazziniere guarda in che stato è lo scaffale in quel momento: finché non ha
sistemato l'articolo di oggi non sa come regolarsi con quello di domani. Gli
articoli si sistemano quindi uno dopo l'altro, come nella bottega della vecchia
LSTM.

`````

`````{tab} Superiore

La sLSTM (memoria *scalare*) conserva la struttura classica, ma introduce il
**gating esponenziale**. Ogni cella contiene un solo numero, e le formule si
leggono una cella alla volta: la memoria e il suo normalizzatore evolvono
secondo

$$
c_t = f_t\, c_{t-1} + i_t\, z_t,
\qquad
n_t = f_t\, n_{t-1} + i_t,
\qquad
h_t = o_t\, \frac{c_t}{n_t},
$$

dove $z_t$ è l'input candidato, $f_t, o_t$ sono i gate di *forget* e di *output*
e $i_t = \exp(\tilde{\imath}_t)$ è il gate di *input* reso esponenziale;
$\tilde{\imath}_t$ è la sua pre-attivazione, cioè il valore che la rete calcola
prima di applicare l'esponenziale. Il denominatore $n_t$ è un normalizzatore che
accumula i gate di input, in modo che la lettura $c_t/n_t$ resti una media ben
scalata.

La sLSTM ha un *memory mixing*, cioè un mescolamento fra le celle di una stessa
testa ma non fra teste diverse: per questo i suoi parametri ricorrenti sono
$d^2/N_h$ invece di $d^2$, dove $N_h$ è il numero di teste. Proprio questo
mescolamento, fatto di collegamenti da stato a stato, la rende per costruzione
una ricorrenza non parallelizzabile: si calcola con un kernel sequenziale, che
gli autori hanno però ottimizzato scrivendolo direttamente in CUDA.

La mLSTM (memoria *matriciale*) è la variante pensata per le GPU. Lo stato
diventa una matrice e prende il nome che ha nelle LSTM, $\mathbf{C}_t$ come
*cell*: è lo stesso $\mathbf{S}_t$ delle formule di RetNet. La matrice
appartiene a $\mathbb{R}^{d\times d}$ e si aggiorna con una **regola di
covarianza**, cioè con un prodotto esterno, come nell'attenzione lineare:

$$
\mathbf{C}_t = f_t\, \mathbf{C}_{t-1} + i_t\, \mathbf{v}_t\, \mathbf{k}_t^\top,
\qquad
\mathbf{n}_t = f_t\, \mathbf{n}_{t-1} + i_t\, \mathbf{k}_t,
\qquad
\mathbf{h}_t = \mathbf{o}_t \odot \frac{\mathbf{C}_t\, \mathbf{q}_t}{\max\!\big(|\mathbf{n}_t^\top \mathbf{q}_t|,\, 1\big)} ,
$$

dove $\mathbf{q}_t, \mathbf{k}_t, \mathbf{v}_t$ sono la query, la chiave e il
valore, $f_t$ e $i_t$ i gate di forget e di input, $\mathbf{n}_t$ il
normalizzatore che accumula le chiavi pesate dai gate e $\mathbf{h}_t$ l'uscita
della cella. Si noti che nelle LSTM $\mathbf{o}_t$ indica il *gate d'uscita*, e
qui ha questo significato; non indica l'uscita della lettura, che nella
retention si scriveva $\mathbf{o}_t = \mathbf{S}_t \mathbf{q}_t$.

Poiché non ha *memory mixing*, la mLSTM è completamente parallelizzabile: è di
fatto un'attenzione lineare con gate e gating esponenziale, in cui la
transizione di stato è il decadimento scalare $f_t$ moltiplicato per l'identità.
Corrisponde quindi alla riga «Mamba-2 / RetNet» della tabella delle ricorrenze
(con $f_t$ data-dipendente, come in Mamba-2), e non a quella di GLA, che ha un
gate per canale. Rispetto alla riga a cui corrisponde ha in più un fattore di
scrittura $i_t$, che nella tabella vale uno.

Resta un problema numerico: un gate esponenziale $i_t = \exp(\tilde{\imath}_t)$
può esplodere. Il rimedio è uno stabilizzatore in scala logaritmica, cioè uno
stato

$$
m_t = \max\!\big(\log f_t + m_{t-1},\; \log i_t\big),
$$

che conserva il logaritmo del peso più grande fra quelli con cui contano le
scritture ancora presenti in memoria. Questo valore si sottrae prima di
calcolare l'esponenziale: è il classico trucco *log-sum-exp*. Perché il
risultato resti identico, però, bisogna riscalare anche la soglia inferiore del
denominatore, che diventa
$\max\big(|\mathbf{n}_t^\top \mathbf{q}_t|,\, e^{-m_t}\big)$. È la forma
stabilizzata che gli autori danno in appendice {cite}`beck2024xlstm`. La
ragione è aritmetica: sottrarre $m_t$ riscala di $e^{-m_t}$ sia $\mathbf{C}_t$
sia $\mathbf{n}_t$; se anche la soglia porta lo stesso fattore, il fattore si
semplifica e le due scritture coincidono per costruzione. La soglia fissa $1$,
invece, non si riscala insieme al resto, e appena il massimo sceglie la soglia
l'uscita cambia.

Lo stabilizzatore in sé non è una novità della mLSTM: gli autori lo introducono
per la sLSTM e qui lo riusano senza modifiche. Nella sLSTM, al contrario, il
secondo passaggio, la riscalatura della soglia, non serve, perché lì la lettura
è il rapporto puro $c_t/n_t$ e il fattore si semplifica da sé.

`````

[La mLSTM, la cella con memoria matriciale, si è rivelata la più importante
nella pratica]{.pt-matita}. Nel 2025 lo stesso gruppo presenta **xLSTM-7B**
{cite}`beck2025xlstm7b`, un modello da 7 miliardi di parametri costruito
soltanto con celle mLSTM e addestrato su 2,3 mila miliardi di token. A quella
dimensione il modello ottiene risultati pari a quelli dei modelli confrontabili,
e mantiene l'inferenza a memoria costante tipica di una ricorrenza.

## Lo stesso scheletro

Le tre architetture hanno storie diverse (un laboratorio industriale insieme a
un'università, una comunità aperta, il ritorno di un pioniere) e fanno scelte
ingegneristiche diverse, ma seguono lo stesso schema delle ricorrenze lineari.
La memoria ha dimensione fissa: si riempie in parallelo mentre il modello
impara, e si consulta un token alla volta, a costo sempre uguale, quando il
modello genera il testo. Lo schema vale per RetNet, per RWKV dalla versione 5 in
poi e per la cella mLSTM. Fa eccezione la sLSTM, che i collegamenti da stato a
stato rendono non lineare e addestrabile solo in sequenza.

[A distinguerle è soprattutto il modo in cui la memoria di ieri sopravvive a
oggi]{.pt-matita}, cioè il gradino che ciascuna occupa nella tabella delle
ricorrenze di {doc}`scrivere meglio nella memoria
</AttenzioneLineare/scrivere-nella-memoria>`. RetNet sbiadisce la memoria con un
ritmo fissato una volta per tutte. La mLSTM di xLSTM, che la sbiadisce con un
ritmo ricalcolato a ogni token, occupa lo stesso gradino di Mamba-2.

RWKV ha percorso tutta la scala in due anni. RWKV-4 (2023) usa ritmi fissi;
RWKV-6 (2024) li ricalcola a ogni token e canale per canale, e occupa così il
gradino di GLA; RWKV-7 (2025), prima di scrivere, cancella la voce che sta per
riscrivere, cioè corregge invece di sommare alla cieca. RWKV-5, che sta in
mezzo, non occupa un gradino proprio: cambia la forma della memoria, ma non il
ritmo con cui la memoria sbiadisce.

Due modelli sullo stesso gradino, d'altra parte, non sono per questo lo stesso
modello. Condividono il modo di far sopravvivere la memoria, ma si distinguono
per tutto il resto: il modo in cui si aprono i gate, ciò che circonda la
memoria, il codice che gira sulla scheda grafica.

`````{tab} Elementare

Lo schema comune ha un'altra eccezione. La prima versione di RWKV, la v4, non
tiene un foglio a righe e colonne come le altre architetture, ma una fila di
numeri, uno per canale, ciascuno dei quali sbiadisce con il proprio ritmo.
Anche questa è attenzione lineare, e il discorso sullo sbiadimento vale allo
stesso modo; ma il foglio, che risponde alle domande per etichetta, in RWKV
arriva solo con la versione 5.

`````

`````{tab} Superiore

In termini tecnici, la transizione di stato è un decadimento scalare
data-indipendente in RetNet ($\gamma \mathbf{I}$) e uno scalare data-dipendente
con gating esponenziale nella mLSTM di xLSTM. In RWKV passa dal decadimento
diagonale fisso della v4 a quello data-dipendente della v6, fino al decadimento
diagonale con correzione di rango uno della v7. Quest'ultimo passaggio non va
confuso con quello che, nella famiglia di Yang, separa la GLA dal Gated
DeltaNet: là si aggiunge la correzione, ma il decadimento per canale lascia il
posto a uno scalare; la v7, invece, conserva il decadimento per canale.

L'affermazione «tutte tengono una memoria che si scrive per prodotto esterno»
richiede una riserva: vale da RWKV-5 in poi, oltre che per RetNet e per la
mLSTM, ma non per RWKV-4, il cui stato è un vettore per canale aggiornato
elemento per elemento e la cui formula non contiene nessuna query. Nella
tassonomia degli articoli è la differenza fra stato *piccolo* e stato *grande*,
cioè il passo compiuto da Eagle.

`````

Gli {doc}`State Space Model </StateSpaceModel/overview>` (S4, Mamba e i loro
discendenti) arrivano allo stesso risultato per un'altra strada, senza passare
dall'attenzione. Partono dalla matematica con cui si descrive un sistema che
evolve nel tempo: la scrivono prima con un tempo che scorre in modo continuo, e
poi la riducono a passi discreti, uno per token.

Anche uno State Space Model, infatti, è una ricorrenza lineare a stato fisso,
con le sue due forme, parallela e ricorrente. Mamba-2 si può scrivere sia come
uno stato che si aggiorna sia come un'attenzione, e i suoi autori chiamano
*dualità* questa doppia scrittura. Grazie alla dualità mostrano che, per i
modelli a decadimento scalare, quelli che sbiadiscono tutta la memoria con un
solo fattore, le due famiglie coincidono {cite}`dao2024mamba2`.

Alla fine del 2025 nessuna di queste architetture aveva sostituito il
Transformer. Lo stato di dimensione fissa, che le rende efficienti, è anche il
loro limite, perché deve comprimere tutto il passato: quando serve ritrovare un
dettaglio preciso in un contesto molto lungo, l'attenzione piena, che conserva
ogni token, resta superiore. Questo compito prende il nome di richiamo
associativo (*associative recall*), e si misura con banchi di prova sintetici
come MQAR {cite}`arora2023zoology` e con compiti di estrazione di informazioni
da testi reali {cite}`arora2024based`.

Da questo limite nascono gli **ibridi**, che alternano pochi strati di
attenzione piena a molti strati lineari. È in questa forma che gli strati
lineari sono entrati nei grandi modelli del 2025: MiniMax-01, a gennaio, ha un
blocco di attenzione softmax ogni sette di attenzione lineare
{cite}`minimax2025minimax01`; Qwen3-Next, a settembre, ne ha uno ogni tre
blocchi Gated DeltaNet {cite}`qwen2025qwen3next`; Kimi Linear, a ottobre, usa lo
stesso rapporto, con una Gated DeltaNet a gate per canale
{cite}`kimi2025linear`.

L'esito, però, restava incerto: a ottobre lo stesso gruppo di
MiniMax è tornato all'attenzione piena con il modello M2, spiegando che in un
sistema di produzione l'attenzione efficiente doveva ancora migliorare prima di
poterla superare {cite}`minimax2025m2attention`.

Questi limiti, e il modo in cui gli ibridi li affrontano, si capiscono meglio
dopo aver conosciuto anche l'altra metà della famiglia, e per questo li riprende
la {doc}`sezione sui limiti e sugli ibridi </StateSpaceModel/panorama-e-limiti>`
del capitolo sugli State Space Model.

`````{tab} Elementare

```{admonition} Da ricordare
:class: important
- RetNet {cite}`sun2023retnet` toglie la softmax e pesa ogni parola passata con
  un fattore che sbiadisce con la distanza, sempre allo stesso modo: le parole
  si confrontano ancora fra loro, ma quanto conta il passato dipende solo da
  quanto è lontano. È come la somma pesata dei voti di uno studente, in cui le
  interrogazioni recenti pesano più di quelle vecchie, e si può calcolare in tre
  modi che danno lo stesso risultato: tutto insieme (per addestrare in fretta),
  uno alla volta tenendo un totale corrente (per generare il testo, a costo
  fisso per parola) e a blocchi (per i testi lunghissimi).
- Il ritmo di sbiadimento di RetNet, però, è deciso a priori ed è uguale per
  ogni parola: è la forma più grossolana di oblio, cieca al contenuto,
  all'opposto dello sbiadimento di Mamba-2, che si regola parola per parola, e
  di GLA, che si regola anche zona per zona della memoria. RetNet, d'altra
  parte, tiene parecchi ritmi affiancati, alcuni rapidi e altri lentissimi, così
  che l'insieme copra sia il passato vicino sia quello lontano.
- RWKV {cite}`peng2023rwkv`, un progetto aperto di comunità, alterna due
  mescolamenti: uno porta l'informazione da una parola all'altra (il compito
  dell'attenzione), l'altro rimescola fra loro i numeri con cui è scritta una
  singola parola. Come le altre architetture, si addestra guardando tutto il
  testo insieme e, quando genera, procede una parola alla volta, con una memoria
  di dimensione fissa.
- Le versioni di RWKV salgono gli stessi gradini dello sbiadimento: prima un
  ritmo fissato una volta per tutte (RWKV-4, 2023), poi un ritmo deciso parola
  per parola e zona per zona (RWKV-6, 2024 {cite}`peng2024eagle`), infine una
  versione che, prima di scrivere, corregge ciò che è già scritto e può
  correggere oltre la misura, ribaltando la voce vecchia (RWKV-7, 2025
  {cite}`peng2025rwkv7`). Il ribaltamento le permette di seguire una situazione
  che cambia, ma nei modelli rilasciati è permesso solo in parte.
- xLSTM {cite}`beck2024xlstm` riapre la bottega della vecchia LSTM di Hochreiter
  {cite}`hochreiter1997long`, con il magazziniere, l'unico scaffale e le tre
  quote fra zero e uno. Toglie il tetto alla quota d'ingresso, tenuta sotto
  controllo da un accorgimento di calcolo perché i numeri non esplodano, e apre
  due botteghe: la sLSTM, con un solo scaffale, che sistema un articolo alla
  volta e in sequenza, e la mLSTM, con un archivio a griglia, che ne sistema
  mille insieme. Un modello da sette miliardi di parametri costruito solo sulla
  seconda {cite}`beck2025xlstm7b` ottiene, a quella dimensione, risultati pari a
  quelli dei modelli confrontabili.
- Il filo comune: RetNet, RWKV e la mLSTM di xLSTM, insieme a GLA, DeltaNet e
  Gated DeltaNet, tengono una memoria di dimensione fissa aggiornata parola per
  parola, e si distinguono soprattutto per il modo in cui la memoria di ieri
  sopravvive a oggi (fa eccezione la sLSTM, che anche durante l'addestramento
  procede una parola dopo l'altra). Gli State Space Model arrivano allo stesso
  schema per un'altra strada.
```

`````

`````{tab} Superiore

```{admonition} Da ricordare
:class: important
- RetNet {cite}`sun2023retnet` sostituisce la softmax con un decadimento
  esponenziale fisso $\gamma$ e permette di eseguire lo stesso calcolo in tre
  forme equivalenti: parallela (addestramento, $O(n^2 d)$), ricorrente
  $\mathbf{S}_t = \gamma \mathbf{S}_{t-1} + \mathbf{v}_t \mathbf{k}_t^\top$
  (inferenza a costo costante rispetto alla lunghezza, $O(d^2)$ per token) e
  a blocchi (contesto lungo, lineare in $n$). È multi-scala: ogni testa usa un
  $\gamma$ diverso.
- Il decadimento di RetNet è scalare, fissato una volta per tutte e uguale per
  ogni token: è la forma più grossolana di oblio, all'opposto dei gate appresi
  di Mamba-2 e GLA.
- RWKV {cite}`peng2023rwkv`, progetto aperto di comunità, alterna *time-mixing*
  (analogo all'attenzione) e *channel-mixing* (analogo alla rete feed-forward),
  entrambi preceduti dal *token-shift*,
  $\mathbf{x}'_t = \boldsymbol{\mu}\odot\mathbf{x}_t +
  (1-\boldsymbol{\mu})\odot\mathbf{x}_{t-1}$:
  si addestra come un Transformer e in inferenza funziona come una RNN a stato
  di dimensione costante.
- L'evoluzione di RWKV va dall'operatore WKV a decadimento fisso (v4) allo stato
  matriciale della v5 (*Eagle*) e al decadimento data-dipendente della v6
  (*Finch*) {cite}`peng2024eagle`, fino alla delta rule generalizzata della v7
  *Goose* {cite}`peng2025rwkv7`, la cui transizione ammette un autovalore
  negativo. Lo *state tracking* e il riconoscimento dei linguaggi regolari sono
  dimostrati per l'architettura con $c = 2$ (o con il decadimento non limitato),
  non per i modelli rilasciati, che con $c = 1$ e $\mathbf{w}_t > e^{-e^{-1/2}}$
  mantengono l'autovalore negativo sopra $-0{,}455$.
- xLSTM {cite}`beck2024xlstm` aggiorna la LSTM di Hochreiter
  {cite}`hochreiter1997long` con il gating esponenziale (stabilizzato in scala
  logaritmica) e con due celle: la sLSTM (memoria scalare, non parallelizzabile)
  e la mLSTM (memoria matriciale $\mathbf{C}_t = f_t \mathbf{C}_{t-1} + i_t
  \mathbf{v}_t \mathbf{k}_t^\top$, parallelizzabile, di fatto un'attenzione
  lineare con decadimento scalare data-dipendente, cioè la riga di Mamba-2 e
  RetNet). xLSTM-7B {cite}`beck2025xlstm7b` porta la mLSTM alla scala dei grandi
  modelli.
- Il filo comune: RetNet, RWKV (dalla v5) e la cella mLSTM di xLSTM, insieme a
  GLA e DeltaNet, sono la stessa RNN lineare a stato fisso; cambia soprattutto
  la transizione di stato, e in pochi casi il termine di scrittura. La sLSTM,
  non lineare, fa eccezione. Gli State Space Model arrivano allo stesso punto
  per un'altra strada, e Mamba-2 dimostra che sulla riga del decadimento scalare
  sono lo stesso modello.
```

`````

Le tre architetture condividono quindi uno schema, una memoria di dimensione
fissa aggiornata token per token, e si distinguono soprattutto nel modo di
farla sopravvivere. Il
{doc}`notebook </AttenzioneLineare/linear-attention-ricorrenza>` mette alla
prova questo schema con un calcolo, e mostra che la forma parallela e quella
ricorrente producono le stesse uscite. Gli {doc}`State Space Model
</StateSpaceModel/overview>` riprendono poi lo stesso schema partendo dai
sistemi dinamici.
