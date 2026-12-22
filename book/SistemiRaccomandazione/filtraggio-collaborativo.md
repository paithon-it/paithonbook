---
titolo_ricerca: "Filtraggio collaborativo: chiedere all'amico giusto"
descrizione: "Che cos'è il filtraggio collaborativo: i vicini, i fattori latenti
  della matrice compressa, un modello in PyTorch e i casi in cui si ferma."
---
# Il filtraggio collaborativo

C'è un algoritmo di raccomandazione che usiamo da sempre, e che non richiede
alcun computer: chiedere consiglio all'amico giusto. Non un amico qualunque, ma
quello con cui, film dopo film, ci siamo sempre trovati d'accordo. Se ha amato
gli stessi film che ho amato io e ne ha visto uno che io non conosco, il suo
entusiasmo è già una previsione di quanto quel film piacerà anche a me. Il
**filtraggio collaborativo** (*collaborative filtering*) traduce questa idea in
un calcolo: prevede i gusti di una persona a partire dai giudizi delle persone
che le somigliano. Il sistema non sa nulla dei film, né la trama, né il genere,
né il regista: conosce soltanto la tabella dei voti, e per prevedere non gli
serve altro.

Il nome risale al 1992 e nasce allo Xerox PARC con Tapestry, un sistema che
filtrava la posta elettronica e i messaggi dei newsgroup
{cite}`goldberg1992using`. Per decidere quali messaggi lasciar passare,
Tapestry guardava le reazioni che altri lettori avevano scritto a mano sui
documenti, ma era l'utente a indicare di quali lettori fidarsi. Due anni dopo
GroupLens automatizzò proprio questo passo, la ricerca dei lettori con i gusti
più vicini ai tuoi {cite}`resnick1994grouplens`.

Le due parole del nome descrivono ciò che accade. Il filtraggio è collaborativo
perché ognuno, quando mette un voto, aiuta senza saperlo degli sconosciuti che
gli somigliano: nessuno collabora di proposito, eppure il lavoro è collettivo.
Ed è un filtraggio perché, davanti a un catalogo enorme, il compito del sistema
è scegliere che cosa lasciar passare, non produrre qualcosa di nuovo: di
centomila titoli te ne arrivano dieci.

## La saggezza dei vicini

La versione più diretta dell'idea si chiama filtraggio collaborativo **a
vicini** (*neighborhood-based*): i «vicini» non sono quelli di casa, ma gli
utenti che hanno votato come te. Il metodo ha due versioni speculari, che
differiscono per il punto di partenza: la prima cerca gli utenti simili, la
seconda gli oggetti simili.

```{figure} ../figures/recommender-collaborative-filtering.svg
:name: fig-matrice-voti
:alt: "Griglia di cinque utenti per cinque film, con i voti da uno a cinque nelle celle riempite e sei celle lasciate vuote. La cella di Carla su Notting Hill è evidenziata in terracotta: è il voto da prevedere. Un tratteggio marca una riga (Bruno, che ha votato in modo simile a Carla) e un altro marca una colonna (Love Actually, il film votato in modo più simile a Notting Hill): sono le due strade da cui si ricava la stima."
:width: 92%

Il compito, in una griglia: quanto piacerà *Notting Hill* a Carla? Per prevedere
una cella vuota si può guardare la riga di chi ha votato in modo simile sui film
che entrambi hanno visto (nel disegno, la riga di Bruno), oppure la colonna dei
film votati in modo simile dalle stesse persone (la colonna di *Love Actually*).
Le due strade si chiamano in inglese *user-based* e *item-based*. Nel disegno
portano alla stessa previsione, due stelle: per la prima è il voto di Bruno a
*Notting Hill*, per la seconda quello di Carla a *Love Actually*.
```

Il vicino indicato nella {numref}`fig-matrice-voti` non è però il più simile a
Carla. La misura di somiglianza più usata è la similarità del coseno,
introdotta nella {doc}`sezione di algebra
lineare </Matematica/algebra-lineare>`; qui la si calcola, per ogni coppia di
utenti, soltanto sui film votati da tutti e due. Con questa misura la
similarità di Carla con Dario è $1{,}00$, con Anna $0{,}99$, con Bruno $0{,}96$
e con Elena $0{,}67$: nella classifica dei più simili, Bruno è soltanto terzo.
Al primo posto c'è Dario, che però ha un solo film in comune con Carla: basta
questo a farlo sembrare identico a lei. È un difetto della misura, e si vede
già su una griglia di venticinque caselle. Al secondo c'è Anna, che ha due film
in comune con Carla, come Bruno, e a *Notting Hill* ha dato una stella sola. Il
disegno indica un solo vicino per semplicità: nella pratica si fa la media dei
voti di più vicini, pesata per la loro somiglianza.

C'è poi un aspetto, il più importante, che il disegno non mostra, perché nella
griglia le celle piene sono la maggioranza. In un catalogo reale ciascuno ha
visto una frazione minuscola dei titoli, e quindi due persone qualsiasi hanno
pochissimi film in comune su cui misurare la somiglianza. [Questa scarsità di
osservazioni, la sparsità, è la vera difficoltà del problema]{.pt-matita}, e da
essa nasce l'idea della fattorizzazione, che riassume ogni utente e ogni film in
un vettore di pochi numeri.

`````{tab} Elementare

La prima versione va da utente a utente. Per consigliare *Notting Hill* a Carla
cerco i suoi «gemelli di gusto»: le persone che, sui film visti sia da loro sia
da lei, hanno dato voti simili ai suoi. I film che uno dei due non ha visto
restano fuori dal confronto, perché una casella vuota vuol dire «non l'ho
visto», non «non mi è piaciuto».

I gemelli sono più d'uno, e non li ascolto tutti. Fra quelli che hanno visto il
film prendo i pochi più somiglianti e faccio la media dei loro voti, pesata in
modo che i gemelli quasi perfetti contino più di quelli che somigliano a Carla
solo in parte. Per avere numeri tondi scegliamo pesi di comodo (sulla griglia
della {numref}`fig-matrice-voti` verrebbero diversi). Supponiamo che Bruno
somigli a Carla con un peso di $0{,}9$ e abbia dato 2 al film, e che Elena le
somigli molto meno, con un peso di $0{,}2$, e abbia dato 4. La previsione non è
la media semplice dei due voti, che sarebbe 3, ma la media pesata
$(0{,}9 \cdot 2 + 0{,}2 \cdot 4) / (0{,}9 + 0{,}2) \approx 2{,}4$ (per la
precisione $2{,}36$), molto vicina al voto di Bruno.

Mancano ancora due correzioni, senza le quali la stima sbaglia in modo
prevedibile. La prima riguarda i vicini che hanno pochi film in comune con
Carla. La somiglianza guarda le proporzioni fra i voti più che i voti stessi:
chi ha dato 4 e 2 a due film e chi ha dato 2 e 1 agli stessi film risultano
identici, perché per entrambi il primo film vale il doppio del secondo. Con un
solo film in comune non c'è alcuna proporzione da confrontare, e la misura
risponde comunque «identici», a chi ha dato 1 come a chi ha dato 5. Per questo
il peso di un vicino si riduce in base al numero di film che ha in comune con
Carla: Dario, che ne ha uno solo, non può contare quanto chi ne ha cinquanta, e
sotto una manciata di film in comune conviene rispondere che non si sa.

La seconda correzione riguarda il metro di giudizio. C'è chi dà 5 a tutto e chi
non supera mai il 3: un 2 dato da chi in media dà 4 è una stroncatura, mentre un
3 dato da chi in media dà 2 è un elogio. Nella media pesata, allora, non entrano
i voti, ma gli scarti di ciascun vicino dalla propria media, e il risultato si
aggiunge alla media di Carla. Bruno in media dà 3, e il suo 2 a *Notting Hill* è
uno scarto di $-1$; anche Elena in media dà 3, e il suo 4 è uno scarto di $+1$.
Con i pesi di prima la media degli scarti vale
$(0{,}9 \cdot (-1) + 0{,}2 \cdot 1) / (0{,}9 + 0{,}2) \approx -0{,}64$, e Carla,
che in media dà $3{,}3$, riceve una previsione di circa $2{,}7$.

La seconda versione va da oggetto a oggetto, e ribalta il punto di vista:
invece di cercare utenti simili, cerco *film* simili. Qui «simili» non vuol
dire dello stesso genere, ma «votati in modo simile dalle stesse persone». È il
celebre «chi ha comprato questo ha comprato anche...» di Amazon: per stimare
quanto ti piacerà un film, guardo i voti che *tu* hai dato ai film che gli
somigliano. Questa versione ha un vantaggio pratico: i gusti delle persone
cambiano, mentre le somiglianze fra i film sono più stabili, e per questo si
possono calcolare in anticipo e aggiornare di rado.

`````

`````{tab} Superiore

Rappresentiamo ogni utente $u$ con la riga $\mathbf{r}_u$ della matrice dei
voti, un vettore che ha tante componenti quanti sono i film, quasi tutte
mancanti. Come misura della somiglianza fra due utenti adottiamo la similarità
del coseno, introdotta nella {doc}`sezione di algebra lineare
</Matematica/algebra-lineare>`, ristretta all'insieme $\mathcal{I}_{uv}$ dei
film votati da entrambi:

$$
\mathrm{sim}(u,v) \;=\;
\frac{\sum_{i \in \mathcal{I}_{uv}} r_{ui}\, r_{vi}}
{\sqrt{\sum_{i \in \mathcal{I}_{uv}} r_{ui}^2}\;
 \sqrt{\sum_{i \in \mathcal{I}_{uv}} r_{vi}^2}} .
$$

La restrizione a $\mathcal{I}_{uv}$ ha una ragione precisa: sui vettori interi
il coseno si può calcolare solo dopo aver deciso che cosa mettere nelle
componenti mancanti. La scelta abituale per il coseno «pieno» è imputare zero,
ma su una scala da 1 a 5 il peggiore dei voti possibili è 1, e lo zero colloca
il film non visto al di sotto di esso: imputare zero è quindi una decisione di
modellazione, non una necessità.

Il voto previsto per l'utente $u$ sul film $i$ è la media dei voti dei vicini,
pesata per la loro somiglianza con l'utente:

$$
\hat{r}_{ui} \;=\; \frac{\sum_{v \in \mathcal{N}_i(u)} \mathrm{sim}(u,v)\; r_{vi}}
{\sum_{v \in \mathcal{N}_i(u)} \lvert \mathrm{sim}(u,v)\rvert} ,
$$

dove $\mathcal{N}_i(u)$ è il vicinato di $u$, cioè l'insieme dei pochi utenti
(tipicamente qualche decina) più simili a $u$ fra quelli che hanno votato $i$, e
$r_{vi}$ è il voto del vicino $v$. Non indichiamo con $k$ la dimensione del
vicinato, come vorrebbe la tradizione dei $k$ vicini più prossimi, perché qui
quella lettera indica il numero di fattori latenti, che è una grandezza del
tutto diversa.

La formula ha due casi degeneri, e il secondo è meno ovvio del primo. Il caso
$|\mathcal{I}_{uv}| = 0$ è evidente: la similarità non è definita e i due
utenti restano scollegati, un falso negativo sgradevole ma riconoscibile. Con
$|\mathcal{I}_{uv}| = 1$, invece, la formula restituisce sempre
$\mathrm{sim}(u,v) = 1$, qualunque siano i due voti: anche se uno ha dato 1 e
l'altro 5, numeratore e denominatore coincidono. Il metodo produce così un
vicino con la similarità massima, e quindi con il peso massimo nella media,
senza che i dati lo giustifichino. Centrare i voti sposta il problema di un
passo senza risolverlo: su un solo film la correlazione di Pearson, che a ogni
voto sottrae la media dell'utente sui film in comune, non è nemmeno definita, e
su due vale $\pm 1$ ogni volta che è definita.

Per sapere quanto spesso si presenti questo caso basta una stima semplice. Se
due utenti hanno $n_u$ e $n_v$ voti, sparsi a caso su $m$ film, in media hanno
in comune $n_u n_v / m$ film; la popolarità, che concentra i voti sugli stessi
titoli, fa salire questa media. Su MovieLens 100K, con $106$ voti a testa in
media su $1.682$ film, la stima uniforme dà quasi sette film in comune, e le
coppie con uno o due film in comune sono una minoranza fra quelle che ne hanno
almeno uno. Sui voti finti del paragrafo sul modello in PyTorch, sedici a testa
su duecento film, la stessa stima dà $1{,}3$, e quelle coppie sono la grande
maggioranza. A decidere è il numero di voti di ciascun utente più che la densità
della matrice, che nei due casi è simile. Nei cataloghi industriali, con qualche
decina di interazioni per utente su milioni di oggetti, la media uniforme scende
molto sotto uno: in quel regime, una coppia che ha almeno un oggetto in comune
quasi sempre ne ha uno solo.

Il correttivo standard è lo **smorzamento per numerosità** (*shrinkage*), che
nella forma di Koren {cite}`koren2008factorization` moltiplica la similarità per
$\frac{|\mathcal{I}_{uv}|}{|\mathcal{I}_{uv}| + \beta}$, dove $\beta$ si calibra
sui dati (in letteratura si va da qualche decina al centinaio). In questo modo
una somiglianza osservata su due film pesa una frazione di una osservata su
cinquanta. Herlocker e colleghi usavano invece, con il nome di *significance
weighting*, il fattore $\min(|\mathcal{I}_{uv}|, 50)/50$
{cite}`herlocker1999algorithmic`. In alternativa si impone una soglia minima su
$|\mathcal{I}_{uv}|$, e sotto quella soglia si dichiara di non sapere.

La formula della previsione fa la media dei voti grezzi, che però non sono
confrontabili da una persona all'altra: c'è chi dà 5 a tutto e chi non supera
mai il 3. Il rimedio consueto consiste nel sottrarre a ciascun voto la media
di chi l'ha dato, e si può applicare in due punti indipendenti. Nella
*previsione* si fa la media degli scarti di ciascun vicino dalla propria media,
e il risultato si riporta sulla scala di $u$:

$$
\hat{r}_{ui} \;=\; \bar{r}_u \;+\;
\frac{\sum_{v \in \mathcal{N}_i(u)} \mathrm{sim}(u,v)\,\big(r_{vi} - \bar{r}_v\big)}
{\sum_{v \in \mathcal{N}_i(u)} \lvert \mathrm{sim}(u,v)\rvert} .
$$

Nella *similarità*, invece, la centratura cambia la metrica, e con essa il
nome. Se la media sottratta è calcolata sui soli film di $\mathcal{I}_{uv}$, si
ottiene esattamente la correlazione di Pearson; se è la media di *tutti* i voti
dell'utente, si ottiene il **coseno centrato** (*mean-centered cosine*), una
variante vicina ma distinta. Le due centrature, nella previsione e nella
similarità, sono indipendenti: si può adottare l'una, l'altra, entrambe o
nessuna.

Anche il nome della correlazione è ambiguo. GroupLens calcolava medie e somme
sui soli articoli votati da entrambi {cite}`resnick1994grouplens`, e la sua è la
correlazione di Pearson in senso stretto. Breese, Heckerman e Kadie, che citano
GroupLens come fonte della formula, sottraggono invece la media di tutti i voti
dell'utente {cite}`breese1998empirical`, e buona parte della letteratura
successiva chiama «correlazione di Pearson» anche questa seconda variante.

La variante item-based lavora sulle *colonne* della matrice
{cite}`sarwar2001item`. Come similarità fra due film, Sarwar e colleghi trovano
migliore il coseno *aggiustato* (*adjusted cosine*), che sottrae a ogni voto la
media di chi l'ha dato, e applica così alle colonne la centratura sull'utente
appena descritta:

$$
\mathrm{sim}(i,j) \;=\;
\frac{\sum_{u \in \mathcal{U}_{ij}} (r_{ui} - \bar{r}_u)(r_{uj} - \bar{r}_u)}
{\sqrt{\sum_{u \in \mathcal{U}_{ij}} (r_{ui} - \bar{r}_u)^2}\;
 \sqrt{\sum_{u \in \mathcal{U}_{ij}} (r_{uj} - \bar{r}_u)^2}} ,
$$

dove $\mathcal{U}_{ij}$ è l'insieme degli utenti che hanno votato sia $i$ sia
$j$, e $\bar{r}_u$ è la media di *tutti* i voti di $u$. La previsione è la media
dei voti che $u$ ha dato ai film più simili a $i$, scelti fra quelli che ha
votato, pesata per la similarità:
$\hat{r}_{ui} = \sum_{j \in \mathcal{N}_u(i)} \mathrm{sim}(i,j)\, r_{uj}
\big/ \sum_{j \in \mathcal{N}_u(i)} \lvert \mathrm{sim}(i,j) \rvert$.

In produzione si preferisce spesso la variante item-based per ragioni di costo,
e Amazon l'ha adottata per il suo motore di raccomandazione
{cite}`linden2003amazon`. La variante user-based deve confrontare $u$ con tutti
gli altri utenti a ogni richiesta, oppure mantenere una matrice di similarità
fra utenti che cambia a ogni voto. Le similarità fra oggetti, invece, sono più
stabili nel tempo e si possono precalcolare offline: un utente con $n_u$ voti
contribuisce a $O(n_u^2)$ coppie di film, per un totale di $O(\sum_u n_u^2)$. Al
momento della richiesta resta soltanto da scorrere i vicini dei pochi film che
l'utente ha già votato.

`````

I metodi a vicini funzionano, e per anni sono stati alla base dei primi sistemi
commerciali, ma la sparsità li danneggia in due modi. In primo luogo, due utenti
con gusti simili e nessun film in comune hanno una similarità non definita, e il
metodo non li collega. In secondo luogo, due utenti con un solo film in comune
risultano identici qualunque voto abbiano dato. Il coseno, infatti, confronta le
direzioni dei vettori, e un vettore con una sola componente positiva punta
sempre dalla stessa parte: ad esempio $(4)$ e $(1)$ hanno similarità $1$,
esattamente come $(4, 2)$ e $(2, 1)$. I due difetti hanno un'unica causa: la
similarità si calcola soltanto sui film votati da entrambi, e in una matrice
quasi vuota questi film sono pochi. Serve quindi un modo di confrontare due
utenti che non dipenda dai film in comune.

## Fattori latenti: la matrice compressa

La **fattorizzazione di matrici** (*matrix factorization*) non confronta fra
loro le righe o le colonne della matrice, ma parte da un'ipotesi: la matrice dei
voti $\mathbf{R}$ ha rango effettivo basso, cioè i gusti di tutti si spiegano
con pochi tratti nascosti, detti latenti. Si cercano allora due matrici strette,
$\mathbf{P}$ con una riga per utente e $\mathbf{Q}$ con una riga per film,
entrambe con $k$ colonne, tali che il prodotto $\mathbf{P}\mathbf{Q}^\top$
approssimi $\mathbf{R}$ nelle celle note ({numref}`fig-matrix-factorization`).
Come $12 = 3 \times 4$ scompone un numero in due fattori, così
$\mathbf{R} \approx \mathbf{P}\mathbf{Q}^\top$ scompone una matrice in due
matrici più piccole. Le righe $\mathbf{p}_u$ di $\mathbf{P}$ e $\mathbf{q}_i$ di
$\mathbf{Q}$ si chiamano **vettori latenti**, o *embedding*, e il voto previsto
si calcola a partire dal loro prodotto scalare. Al {doc}`Netflix Prize
</SistemiRaccomandazione/overview>` questi modelli si dimostrarono superiori ai
metodi a vicini {cite}`koren2009matrix`.

```{figure} ../figures/matrix-factorization.svg
:name: fig-matrix-factorization
:alt: La grande matrice sparsa dei voti R è approssimata dal prodotto di due matrici strette, P con una riga per utente e Q trasposta con una colonna per film, entrambe con k fattori latenti.
:width: 95%

La matrice dei voti $\mathbf{R}$, $n$ utenti per $m$ film e quasi tutta vuota, è
approssimata dal prodotto $\mathbf{P}\mathbf{Q}^\top$. Delle due matrici,
$\mathbf{P}$ ha una riga per utente e $\mathbf{Q}$ una riga per film, entrambe
con $k \ll \min(n, m)$ colonne; la trasposta $\mathbf{Q}^\top$ mette i film
sulle colonne, perché le dimensioni del prodotto combacino. Il voto previsto per
$(u, i)$ è il prodotto scalare fra la riga $u$ di $\mathbf{P}$ e la colonna $i$
di $\mathbf{Q}^\top$; il modello completo vi aggiunge la media globale e due
correzioni, una per utente e una per film.
```

`````{tab} Elementare

Ogni film si può descrivere con una scheda di poche «manopole»: quanto è
commedia e quanto dramma, quanto è mainstream e quanto di nicchia, quanto punta
sull'azione. Anche ogni persona si descrive con una scheda che ha le *stesse*
manopole, e la previsione diventa un confronto fra le due schede, voce per voce:
si moltiplicano i valori della stessa manopola e si sommano i prodotti. Se Anna
ha «commedia $0{,}9$, azione $0{,}1$» e un film ha «commedia $0{,}8$, azione
$0{,}2$», l'affinità fra i due è
$0{,}9 \cdot 0{,}8 + 0{,}1 \cdot 0{,}2 = 0{,}74$. Con un film d'azione puro
(«commedia $0{,}1$, azione $0{,}9$») verrebbe invece
$0{,}9 \cdot 0{,}1 + 0{,}1 \cdot 0{,}9 = 0{,}18$: la prima affinità è più di
quattro volte la seconda.

L'affinità, però, non è ancora un voto in stelle. Per ottenerlo si parte dal
voto medio del sito e lo si corregge due volte: una per quanto quella persona
vota più alto o più basso degli altri, l'altra per quanto quel film è apprezzato
più o meno degli altri. Se sul sito si danno in media $3{,}4$ stelle, Anna vota
mezza stella sotto la media e il film riceve quattro decimi sopra, la previsione
è $3{,}4 - 0{,}5 + 0{,}4 + 0{,}74 = 4{,}04$. Le due correzioni spiegano la parte
facile del voto, e alle manopole resta da spiegare soltanto l'incontro fra
quella persona e quel film.

Le schede hanno due vantaggi sui gemelli di gusto: si possono confrontare anche
fra due persone che non hanno nessun film in comune, e riducono una riga della
tabella larga diecimila colonne a una scheda di venti manopole.

Nessuno sceglie le manopole, e nessun esperto assegna etichette ai film:
l'algoritmo riceve soltanto la tabella dei voti e cerca i numeri da scrivere
nelle schede in modo che, confrontandole, si ritrovino i voti già dati. Questi
numeri non stanno fra $0$ e $1$ come nell'esempio, ma possono essere anche
negativi: un valore negativo sulla manopola «commedia» dice che quella persona
evita le commedie. I tratti che l'algoritmo trova si chiamano **fattori
latenti** (*latent factors*), perché sono nascosti nei dati e nessuno li ha mai
dichiarati; guardati a cose fatte, somigliano spesso a «commedia/dramma» o a
«mainstream/nicchia».

Quanto alle caselle vuote, riempirle di zeri sarebbe un errore grave: su una
scala che parte da 1, uno zero vorrebbe dire «peggio del voto peggiore», mentre
una casella vuota vuol dire soltanto «non lo so». Per questo l'algoritmo non le
considera: cerca i valori delle manopole che riproducono i voti *che ci sono*, e
nelle caselle vuote scrive il voto che risulta dal confronto delle due schede.

C'è poi il caso in cui nessuno dà stelle: su molti siti si sa soltanto che cosa
una persona ha aperto, e quante volte. Qui la casella vuota cambia ruolo: non
vuol più dire «non lo so», ma diventa l'unica cosa che somigli a un no, perché
tutte le caselle piene sono dei sì. Allora nessuna casella resta esclusa, e
ciascuna riceve, oltre al suo sì o al suo no, un secondo numero, che dice quanto
si crede a quel sì o a quel no. Chi ha rivisto una serie dieci volte è un sì
solido; chi non l'ha mai aperta è un no debolissimo, perché forse nessuno
gliel'ha mai proposta.

`````

`````{tab} Superiore

Associamo a ogni utente $u$ un vettore $\mathbf{p}_u \in \mathbb{R}^k$ e a ogni
film $i$ un vettore $\mathbf{q}_i \in \mathbb{R}^k$, dove $k$ è di solito
dell'ordine delle decine o delle centinaia, mentre la matrice originale ha
decine di migliaia di colonne. Il voto previsto è

$$
\hat{r}_{ui} \;=\; \mu + b_u + b_i + \mathbf{p}_u^\top \mathbf{q}_i ,
$$

dove $\mu$ è la media globale dei voti, $b_u$ è il bias dell'utente (quanto vota
sopra o sotto la media), $b_i$ è il bias del film (quanto è votato sopra o sotto
la media), e il prodotto scalare $\mathbf{p}_u^\top \mathbf{q}_i$ descrive
l'interazione personale fra i gusti di $u$ e i tratti di $i$. I parametri si
stimano minimizzando l'errore quadratico sul solo insieme $\mathcal{K}$ dei voti
osservati, con una regolarizzazione $L_2$:

$$
\mathcal{L} \;=\; \sum_{(u,i)\in\mathcal{K}} \Big[
\big(r_{ui} - \hat{r}_{ui}\big)^2
\;+\; \lambda \big(\lVert \mathbf{p}_u\rVert^2 + \lVert \mathbf{q}_i\rVert^2 + b_u^2 + b_i^2\big)
\Big] ,
$$

dove $\lambda$ regola il compromesso fra l'aderenza ai voti noti e la semplicità
dei fattori.

Il vincolo «solo celle osservate» distingue questo problema dalla SVD
dell'algebra lineare. Su una matrice completa la migliore approssimazione di
rango $k$ in norma di Frobenius ha forma chiusa, la SVD troncata: è il teorema
di Eckart e Young, presentato nella {doc}`sezione su ortogonalità e proiezioni
</Matematica/ortogonalita-proiezioni>`. Se mancano dei valori, quella
forma chiusa non esiste più. Anche trascurando la penalità, minimizzare
l'errore sulle sole celle osservate è un'approssimazione di rango basso
*pesata* (con peso $1$ sulle celle note e $0$ sulle altre), un problema non
convesso e NP-difficile già per rango uno {cite}`gillis2011lowrank`, per cui
nella pratica ci si accontenta di un minimo locale. Riempire di zeri le celle
vuote per tornare alla SVD vorrebbe dire dichiarare che ogni film non visto
vale zero stelle. Nella fattorizzazione per feedback esplicito, quindi, le
celle vuote sono incognite e restano fuori dalla somma. Se nel gergo del
Netflix Prize il metodo si chiama ancora «SVD», è per un'eredità del nome: il
legame con la SVD vale soltanto per la matrice completa. A renderlo popolare fu
Simon Funk, che l’11 dicembre 2006 descrisse in un post come addestrarlo con la
discesa del gradiente sui soli voti noti, un fattore alla volta
{cite}`funk2006netflix`.

Questo vincolo, però, vale per il feedback esplicito e non è una proprietà
generale della raccomandazione: sul feedback implicito il metodo canonico fa
l'opposto. Hu, Koren e Volinsky osservano che il feedback raccolto fornisce
*soltanto* esempi positivi, mentre il segnale negativo sta nelle celle mancanti
{cite}`hu2008collaborative`. Il loro modello introduce quindi due quantità
distinte. La prima, che chiamiamo $\pi_{ui}$ per non usare due volte la stessa
lettera, è una **preferenza** $\pi_{ui} = \mathbb{1}[n_{ui} > 0]$, che vale $1$
se un'interazione c'è stata. La seconda è una **confidenza** $c_{ui} = 1 +
\alpha\, n_{ui}$, con $\alpha > 0$ da scegliere sui dati, che dice quanto
crediamo a quella preferenza: chi ha guardato una serie dieci volte è un caso
più solido di chi l'ha aperta una sera. Qui $n_{ui}$ non è un voto, ma il
conteggio delle interazioni, che è tutto ciò che il feedback implicito lascia.
Il modello non ha né la media globale né i bias, e si minimizza

$$
\sum_{u,i} c_{ui}\big(\pi_{ui} - \mathbf{p}_u^\top \mathbf{q}_i\big)^2
+ \lambda \Big( \sum_u \lVert \mathbf{p}_u \rVert^2 + \sum_i \lVert \mathbf{q}_i \rVert^2 \Big),
$$

dove la somma corre su tutte le celle, osservate e non osservate. Il cambiamento
è profondo: i termini della somma diventano miliardi, la discesa stocastica
sulle triple non è più praticabile per questa loss, e la scelta dei minimi
quadrati alternati (ALS) non è più indifferente. Fissati i $\mathbf{q}_i$, ogni
$\mathbf{p}_u$ ha la soluzione in forma chiusa $\mathbf{p}_u = (\mathbf{Q}^\top
\mathbf{C}^u \mathbf{Q} + \lambda \mathbf{I})^{-1} \mathbf{Q}^\top \mathbf{C}^u
\boldsymbol{\pi}_u$, dove $\mathbf{Q}$ ha i $\mathbf{q}_i^\top$ per righe,
$\mathbf{C}^u = \mathrm{diag}(c_{u1}, \dots, c_{um})$ e $\boldsymbol{\pi}_u$ è
il vettore delle preferenze di $u$.

L'accorgimento che rende praticabile questa soluzione è l'identità
$\mathbf{Q}^\top \mathbf{C}^u \mathbf{Q} = \mathbf{Q}^\top
\mathbf{Q} + \mathbf{Q}^\top (\mathbf{C}^u - \mathbf{I}) \mathbf{Q}$. Il primo
termine è lo stesso per tutti gli utenti e si calcola una volta sola, in
$O(m k^2)$; la matrice $\mathbf{C}^u - \mathbf{I}$, come il vettore
$\boldsymbol{\pi}_u$, è diversa da zero solo sulle $n_u$ interazioni di $u$. Il
costo per utente scende quindi a $O(n_u k^2 + k^3)$ invece di $O(m k^2)$, e
quello di un passaggio completo su utenti e oggetti a
$O(k^2 |\mathcal{S}| + k^3 (n + m))$, dove $\mathcal{S}$ è l'insieme delle
interazioni: il costo è lineare nella quantità di dati, non nel numero delle
celle. Si noti che qui $\lambda$ non è moltiplicato per $n_u$, come accade
invece nella versione per il caso esplicito. Il metodo si chiama iALS, ha quasi
vent'anni ed è tutt'altro che superato: ricalibrato con cura, resta competitivo
con i metodi più recenti sugli stessi banchi di prova su cui questi erano stati
presentati {cite}`rendle2022revisiting`.

Per il caso esplicito restano due algoritmi di ottimizzazione fra cui
scegliere. La discesa stocastica del gradiente (SGD) considera le triple $(u,
i, r_{ui})$ una alla volta: calcolato l'errore $e_{ui} = r_{ui} -
\hat{r}_{ui}$, aggiorna, con un tasso di apprendimento $\eta$ che assorbe il
fattore $2$ della derivata, $b_u \leftarrow b_u + \eta\,(e_{ui} - \lambda
b_u)$, $b_i \leftarrow b_i + \eta\,(e_{ui} - \lambda b_i)$, $\mathbf{p}_u
\leftarrow \mathbf{p}_u + \eta\,(e_{ui}\,\mathbf{q}_i - \lambda\,\mathbf{p}_u)$
e $\mathbf{q}_i \leftarrow \mathbf{q}_i + \eta\,(e_{ui}\,\mathbf{p}_u -
\lambda\,\mathbf{q}_i)$, con un costo di $O(k)$ per voto
{cite}`koren2009matrix`. L'ALS, invece, alterna $\mathbf{P}$ e $\mathbf{Q}$ e
ogni volta risolve in forma chiusa il problema che resta: fissata $\mathbf{Q}$,
il calcolo di ogni $\mathbf{p}_u$ è una regressione ridge sui film che $u$ ha
votato. Trascurando per brevità i bias, siano $\mathbf{Q}_u$ la matrice che ha
per righe i $\mathbf{q}_i^\top$ di quei film e $\tilde{\mathbf{r}}_u$ il
vettore dei voti corrispondenti; allora

$$
\mathbf{p}_u = \big(\mathbf{Q}_u^\top \mathbf{Q}_u + \lambda\, n_u\, \mathbf{I}\big)^{-1}
\mathbf{Q}_u^\top \tilde{\mathbf{r}}_u ,
$$

dove $n_u$ è il numero di voti dell'utente, da non confondere con il numero $n$
degli utenti. Il fattore $n_u$ davanti a $\lambda$ discende dall'aver scritto la
penalità dentro la somma sulle coppie osservate, che penalizza ogni
$\mathbf{p}_u$ una volta per ciascuno dei suoi voti. È la
*weighted-λ-regularization* con cui Zhou e colleghi addestrarono l'ALS sui dati
del Netflix Prize {cite}`zhou2008largescale`: la penalità cresce con il numero
di voti dell'utente, e così la scelta di $\lambda$ dipende meno da quanti voti
ha ciascuno. Il costo è $O(n_u k^2 + k^3)$ per utente, e ogni utente si risolve
indipendentemente dagli altri.

In sintesi, la SGD è più semplice e più veloce sui dati espliciti e sparsi; ALS
si parallelizza meglio, e diventa la scelta naturale quando ogni cella conta,
come nel caso implicito (dove l'alternativa è la discesa per coordinate, che
sfrutta lo stesso termine comune $\mathbf{Q}^\top\mathbf{Q}$). In nessuno dei
due casi c'è la garanzia di arrivare a un minimo globale. Il problema è infatti
convesso in $\mathbf{P}$ e in $\mathbf{Q}$ *separatamente*, e per questo ha
senso alternare; non lo è però nelle due matrici insieme, e il punto a cui si
arriva dipende quindi anche da quello da cui si è partiti.

`````

[I fattori latenti non hanno un significato fissato in partenza]{.pt-matita}.
Il prodotto $\mathbf{P}\mathbf{Q}^\top$, infatti, resta lo stesso se si
sostituisce $\mathbf{P}$ con $\mathbf{P}\mathbf{A}$ e $\mathbf{Q}$ con
$\mathbf{Q}\mathbf{A}^{-\top}$, per qualunque matrice invertibile $\mathbf{A}$
di dimensioni $k \times k$, perché
$\mathbf{P}\mathbf{A}\,(\mathbf{Q}\mathbf{A}^{-\top})^\top =
\mathbf{P}\mathbf{A}\mathbf{A}^{-1}\mathbf{Q}^\top$. Se si aggiunge la penalità
$L_2$, la loss resta invariata soltanto per le rotazioni e le riflessioni. Ogni
fattore è quindi definito solo a meno di una trasformazione, e nessuna
coordinata si può chiamare «commedia» se non dopo averla confrontata con
un'etichetta esterna. Per questo una raccomandazione ottenuta con la
fattorizzazione è difficile da spiegare, e le spiegazioni che si leggono nelle
interfacce («perché hai visto X») si ricavano più facilmente dalla variante
oggetto-oggetto del filtraggio a vicini.

## Il modello in PyTorch

Il dataset classico su cui si provano questi modelli è **MovieLens**
{cite}`harper2015movielens`, una raccolta di voti veri messa insieme dal sito
omonimo del gruppo GroupLens dell'Università del Minnesota, attivo dal 1997. La
versione storica, MovieLens 100K, contiene 100.000 voti da 1 a 5 dati da 943
utenti a 1.682 film, con almeno 20 voti per utente. È un dataset più piccolo di
quello di Netflix, e da più di vent'anni è un banco di prova standard del
settore.

Qui però i voti li inventiamo, così il codice gira subito senza scaricare
niente. Hanno la stessa forma di quelli veri, cioè un elenco di terzetti
(utente, film, voto), e per passare a MovieLens basterebbe leggere il suo file
invece di generarli. Restano due differenze, e incidono sui risultati. La prima
è che i nostri voti escono da una formula e sono numeri con la virgola, mentre
quelli di MovieLens sono stati dati da persone, in stelle intere. La seconda è
la densità: la nostra tabella sarà piena al 10% circa, più di quella di
MovieLens 100K. Lì i 100.000 voti stanno in una tabella di $943 \times 1.682$
celle, poco meno di un milione e seicentomila, e la riempiono al 6,3%. Eppure,
fra i banchi di prova del settore, MovieLens 100K è già uno dei meno vuoti. Su
un esempio piccolo come il nostro, con la sparsità reale non resterebbero
abbastanza voti per addestrare il modello in trenta secondi.

Il modello traduce alla lettera la formula della fattorizzazione.
`nn.Embedding(n, k)` è una matrice di parametri $n \times k$ che, ricevuto un
indice, restituisce la riga corrispondente. Nel modello `P` e `Q` contengono i
vettori latenti $\mathbf{p}_u$ e $\mathbf{q}_i$, mentre `b_u` e `b_i` contengono
i bias, cioè la tendenza di ciascun utente a votare sopra o sotto la media e di
ciascun film a essere votato sopra o sotto la media. Il metodo `forward` calcola
il prodotto scalare come moltiplicazione elemento per elemento seguita da una
somma.

```python
import torch
from torch import nn

class FattorizzazioneMatrici(nn.Module):
    def __init__(self, n_utenti, n_film, k=32):
        super().__init__()
        self.P = nn.Embedding(n_utenti, k)    # fattori latenti degli utenti
        self.Q = nn.Embedding(n_film, k)      # fattori latenti dei film
        self.b_u = nn.Embedding(n_utenti, 1)  # bias di utente
        self.b_i = nn.Embedding(n_film, 1)    # bias di film
        self.mu = nn.Parameter(torch.tensor(3.0))  # media globale
        nn.init.normal_(self.P.weight, std=0.05)   # si parte quasi dalla media
        nn.init.normal_(self.Q.weight, std=0.05)
        nn.init.zeros_(self.b_u.weight)
        nn.init.zeros_(self.b_i.weight)

    def forward(self, u, i):
        interazione = (self.P(u) * self.Q(i)).sum(dim=1)  # prodotto scalare
        return (self.mu + self.b_u(u).squeeze(1)
                + self.b_i(i).squeeze(1) + interazione)
```

I nostri voti finti nascono da fattori «veri» nascosti, che il modello non vede:
riceve soltanto i terzetti, come riceverebbe i voti di MovieLens.

```python
from torch.utils.data import DataLoader, TensorDataset

torch.manual_seed(0)
n_utenti, n_film, k_vero = 300, 200, 4

P_vero = torch.randn(n_utenti, k_vero)   # gusti "veri", nascosti
Q_vero = torch.randn(n_film, k_vero)     # tratti "veri", nascosti

n_voti = 6_000        # 6.000 voti su 60.000 celle: matrice piena al 10% circa
u = torch.randint(0, n_utenti, (n_voti,))
i = torch.randint(0, n_film, (n_voti,))
affinita = (P_vero[u] * Q_vero[i]).sum(1)
voti = (3 + 1.2 * affinita / affinita.std()).clamp(1, 5)  # scala 1-5

# 80% per imparare, 20% messo da parte: su questi il modello non si addestra,
# e sono gli unici su cui il suo errore vorra' dire qualcosa
perm = torch.randperm(n_voti)
tr, te = perm[:4_800], perm[4_800:]
loader = DataLoader(TensorDataset(u[tr], i[tr], voti[tr]),
                    batch_size=256, shuffle=True)

celle = {*zip(u.tolist(), i.tolist())}
viste = {*zip(u[tr].tolist(), i[tr].tolist())}
ripetute = sum(c in viste for c in zip(u[te].tolist(), i[te].tolist()))
print(f"celle distinte: {len(celle)} su {n_voti} voti")
print(f"voti tenuti da parte su celle gia' viste: {ripetute} su {len(te)}")

# quanti film hanno in comune due utenti, sui voti di addestramento
votato = torch.zeros(n_utenti, n_film)
votato[u[tr], i[tr]] = 1
comuni = (votato @ votato.T).triu(1)    # una cella per ogni coppia di utenti
in_comune = comuni[comuni > 0]
n_coppie = n_utenti * (n_utenti - 1) // 2
print(f"coppie di utenti con almeno un film in comune: "
      f"{len(in_comune) / n_coppie:.0%}")
print(f"  e fra queste, con uno o due soltanto: "
      f"{(in_comune <= 2).float().mean():.0%}")
```

```text
celle distinte: 5723 su 6000 voti
voti tenuti da parte su celle gia' viste: 91 su 1200
coppie di utenti con almeno un film in comune: 70%
  e fra queste, con uno o due soltanto: 83%
```

I voti si estraggono a caso, quindi la stessa coppia (utente, film) può uscire
due volte, e in effetti succede. I casi sono pochi e non cambiano le
conclusioni, ma sono una **fuga di informazione** (*data leakage*): con questo
nome il paragrafo su come si misura una classifica, nella
{doc}`raccomandazione neurale <raccomandazione-neurale>`, indica un difetto
molto diffuso. Su quelle celle il modello non deve indovinare niente, perché
gli basta ricordare il voto già visto, e l'errore che leggeremo fra poco ne
risulta un poco più basso del vero.

Il conteggio dei film in comune fra coppie di utenti riporta invece ai metodi a
vicini. Su questi voti, sedici a testa su duecento film, il 70% delle coppie di
utenti ha almeno un film in comune, e di queste l’83% ne ha uno o due soltanto.
È il regime in cui la similarità calcolata sui film in comune fa sembrare
identici utenti che non lo sono, e per questo qui si passa direttamente ai
fattori latenti.

L'addestramento è un normale ciclo di PyTorch. Un passaggio completo sui voti
si chiama epoca, e i voti vi entrano a gruppi (*batch*): per ogni gruppo il
modello fa le sue previsioni, si calcola di quanto ha sbagliato, e
l'ottimizzatore aggiorna i vettori latenti. L'errore si misura con l'errore
quadratico medio, la MSE incontrata nella {doc}`sezione sulle
metriche </MachineLearning/metriche>`. Il Netflix Prize usava l'RMSE, cioè la
radice quadrata della MSE stampata dal codice. Una MSE di $0{,}35$ corrisponde
quindi a un errore di circa $0{,}59$ stelle, perché $\sqrt{0{,}35} \approx
0{,}59$.

Alla loss si aggiunge la regolarizzazione $L_2$ della formula, che nel codice
corrisponde al `weight_decay` dell'ottimizzatore: a ogni passo spinge i
parametri verso lo zero, e impedisce che crescano a dismisura pur di riprodurre
i voti già noti. Qui vale $10^{-4}$; il valore giusto si sceglie dopo, guardando
i risultati.

```python
torch.manual_seed(0)                        # la partenza del modello, fissata
modello = FattorizzazioneMatrici(n_utenti, n_film, k=8)
ottim = torch.optim.Adam(modello.parameters(), lr=0.01, weight_decay=1e-4)
criterio = nn.MSELoss()

# il metro di paragone: prevedere per tutti la media dei voti di addestramento
banale = criterio(voti[tr].mean().expand_as(voti[te]), voti[te]).item()

for epoca in range(30):
    for batch_u, batch_i, batch_r in loader:
        pred = modello(batch_u, batch_i)
        loss = criterio(pred, batch_r)      # MSE sui soli voti osservati
        ottim.zero_grad()
        loss.backward()
        ottim.step()
    if (epoca + 1) % 10 == 0:
        with torch.no_grad():               # il modello a fine epoca
            visti = criterio(modello(u[tr], i[tr]), voti[tr]).item()
            fuori = criterio(modello(u[te], i[te]), voti[te]).item()
        print(f"epoca {epoca + 1:2d} · MSE visti {visti:.3f}"
              f" · MSE tenuti da parte {fuori:.3f} · banale {banale:.3f}")
```

```text
epoca 10 · MSE visti 0.123 · MSE tenuti da parte 0.705 · banale 0.997
epoca 20 · MSE visti 0.034 · MSE tenuti da parte 0.481 · banale 0.997
epoca 30 · MSE visti 0.014 · MSE tenuti da parte 0.348 · banale 0.997
```

Sui voti di addestramento l'MSE scende a $0{,}014$, praticamente zero, ma
questo numero, da solo, non dimostra niente. Il modello ha infatti $(300 + 200)
\cdot 8 + 500 + 1 = 4.501$ parametri: un vettore di otto numeri per ciascuno
dei 300 utenti e dei 200 film, un bias per ciascuno di loro e la media globale.
L'otto è il `k=8` del codice, il doppio dei quattro fattori con cui i voti sono
stati costruiti, perché nei dati reali quel numero non si conosce. I voti di
addestramento sono $4.800$, quasi un parametro per voto, e con tanta libertà un
errore basso su quei voti è ciò che ci si aspetta anche da un modello che li ha
soltanto memorizzati.

Il numero che conta è l'errore sui voti tenuti da parte, che non entrano
nell'addestramento (anche se 91 stanno su celle già viste). Su questi voti l'MSE
si ferma a $0{,}35$, circa un terzo dello $0{,}997$ della previsione banale,
quella che dà a tutti il voto medio: il modello ha quindi imparato qualcosa di
vero, anche se in stelle il vantaggio si riduce, $0{,}59$ contro $1{,}00$.
Questo errore, però, è venticinque volte quello sui voti di addestramento, e lo
scarto fra i due misura quanto il modello ha memorizzato, cioè l'overfitting
descritto nella {doc}`sezione sulla validazione
</MachineLearning/overfitting-validazione>`. Per questo il 20% dei voti viene
messo da parte prima ancora di cominciare.

Con la stessa misura si sceglie il valore di `weight_decay`. L'addestramento si
ripete da cinque partenze diverse (cinque semi per l'inizializzazione), provando
quattro valori con Adam e due con AdamW, una variante di Adam che applica la
regolarizzazione in un altro punto del passo. Per ciascun valore si guardano
l'intervallo in cui cadono gli errori delle cinque partenze e la norma media
dei vettori $\mathbf{p}_u$, che dice quanto la regolarizzazione li ha
accorciati.

```python
def addestra(ottimizzatore, lam, seme):
    torch.manual_seed(seme)
    m = FattorizzazioneMatrici(n_utenti, n_film, k=8)
    ott = ottimizzatore(m.parameters(), lr=0.01, weight_decay=lam)
    for _ in range(30):
        for bu, bi, br in loader:
            loss = criterio(m(bu, bi), br)
            ott.zero_grad()
            loss.backward()
            ott.step()
    with torch.no_grad():
        return (criterio(m(u[tr], i[tr]), voti[tr]).item(),
                criterio(m(u[te], i[te]), voti[te]).item(),
                m.P.weight.norm(dim=1).mean().item())

prove = [(torch.optim.Adam, 0), (torch.optim.Adam, 1e-4),
         (torch.optim.Adam, 1e-3), (torch.optim.Adam, 1e-2),
         (torch.optim.AdamW, 1e-4), (torch.optim.AdamW, 1e-1)]
print(f"{'':5}  {'weight_decay':>12}   {'MSE visti':11}  "
      f"{'MSE tenuti da parte':25}   norma di p_u")
for ottimizzatore, lam in prove:
    esiti = torch.tensor([addestra(ottimizzatore, lam, s) for s in range(5)])
    visti, fuori, norma = esiti.T
    print(f"{ottimizzatore.__name__:5}  {lam:>12g}   "
          f"{visti.min():.3f}-{visti.max():.3f}  "
          f"{fuori.min():.3f}-{fuori.max():.3f} (media {fuori.mean():.3f})"
          f"   {norma.mean():.2f}")
```

```text
       weight_decay   MSE visti    MSE tenuti da parte         norma di p_u
Adam              0   0.010-0.016  0.396-0.545 (media 0.446)   1.36
Adam         0.0001   0.009-0.014  0.271-0.348 (media 0.315)   1.27
Adam          0.001   0.075-0.077  0.282-0.294 (media 0.289)   1.00
Adam           0.01   0.979-0.979  1.015-1.017 (media 1.016)   0.00
AdamW        0.0001   0.010-0.016  0.396-0.544 (media 0.446)   1.36
AdamW           0.1   0.011-0.015  0.294-0.365 (media 0.323)   1.29
```

Senza regolarizzazione, l'errore sui voti tenuti da parte va da $0{,}39$ a
$0{,}55$, secondo la partenza. Con $10^{-4}$ l'errore di addestramento non
cambia, ma quello sui voti nuovi scende fra $0{,}27$ e $0{,}35$: il peggiore
dei cinque modelli regolarizzati batte il migliore dei cinque senza
regolarizzazione. Passando a $10^{-3}$ l'errore di addestramento sale a
$0{,}08$, mentre quello sui voti nuovi scende ancora un poco in media
($0{,}289$ contro $0{,}315$) e, soprattutto, quasi non dipende più dalla
partenza. A $10^{-2}$, infine, i vettori latenti finiscono a zero (norma
$0{,}00$) e il modello non personalizza più. Restano la media e i bias; questi
ultimi, stimati su sedici voti per utente e ventiquattro per film, contengono
più rumore che informazione, perché nella formula che genera i nostri voti i
bias non ci sono, e l'errore ($1{,}016$) supera quello della previsione banale.

Il valore buono sta in mezzo, e si cerca sui dati. In questo esempio, però, gli
stessi voti messi da parte servono sia a scegliere il valore sia a misurare
l'errore, che risulta quindi un po’ ottimista: per un numero da riportare
servirebbe un terzo insieme di voti, distinto dai primi due.

Con $10^{-4}$ AdamW dà praticamente gli stessi numeri del modello senza
regolarizzazione. Dei due valori provati, quello che si avvicina all'effetto di
Adam con $10^{-4}$ è $10^{-1}$, mille volte più grande. Dunque [lo stesso
numero, in due ottimizzatori quasi uguali, produce una regolarizzazione
diversa]{.pt-matita}. La ragione sta nel modo in cui la regolarizzazione del
codice si discosta da quella della formula.

`````{tab} Elementare

La regolarizzazione fa da freno: a ogni ritocco riporta un po’ verso lo zero
tutte le manopole delle schede. In questo modo una manopola si allontana dallo
zero solo se i voti la spingono più forte del freno, e il modello non può
inventarsi numeri enormi per riprodurre un voto isolato. Quanto stringere il
freno lo dicono i voti messi da parte. Se il freno è troppo allentato, il
modello impara i voti a memoria; se è troppo stretto, le manopole restano tutte
a zero, cioè il modello dà a ciascuno soltanto la media del sito con le sue due
correzioni, e nel nostro esempio sbaglia più di chi desse a tutti il voto
medio.

Nel codice, però, il freno differisce da quello della formula in tre punti. Il
primo è che frena tutte le manopole a ogni ritocco, anche quelle delle persone
e dei film che in quel momento non sono coinvolti. Il secondo è che frena
perfino il numero che contiene la media dei voti del sito, che non andrebbe
toccato, perché non inventa niente: registra un fatto. Il terzo riguarda Adam,
che fa passi più o meno della stessa lunghezza qualunque sia la spinta che
riceve, e quindi ingrandisce le spinte piccole. La spinta del freno è
piccolissima, e Adam la ingrandisce come tutte le altre, mentre AdamW la tiene
fuori da questo ingrandimento. Per questo lo stesso numero scritto nel codice
frena circa mille volte di più in Adam che in AdamW.

`````

`````{tab} Superiore

Il parametro `weight_decay` si discosta dalla penalità della formula in tre
punti. In primo luogo penalizza a ogni passo *tutti* i parametri, non soltanto
i $\mathbf{p}_u, \mathbf{q}_i, b_u, b_i$ delle coppie del batch; nella loss,
invece, la penalità sta dentro la somma su $\mathcal{K}$, e ogni $\mathbf{p}_u$
vi compare una volta per ciascuno dei suoi voti, cioè con peso $\lambda n_u$.
In secondo luogo agisce anche sulla media globale $\mu$, che il regolarizzatore
della loss non include, e la attira verso zero invece che verso la media dei
voti. In terzo luogo, in Adam il termine $\lambda\theta$ entra nel gradiente,
$g = \partial\mathcal{L}/\partial\theta + \lambda\theta$, e l'aggiornamento
$\theta \leftarrow \theta - \eta\,\hat{m}/(\sqrt{\hat{v}} + \varepsilon)$ lo
divide per la radice del momento secondo, come spiega la {doc}`sezione
sull'ottimizzazione </DeepLearning/ottimizzazione-regolarizzazione>`. Il
decadimento effettivo vale quindi circa $\eta\lambda/\sqrt{\hat{v}}$: è diverso
per ogni parametro, e tanto più forte quanto più piccoli sono i suoi gradienti.
C'è poi una differenza di scala: nel codice l'errore quadratico è una media sul
batch, mentre la penalità vi si aggiunge per intero, e quindi i valori dei due
$\lambda$ non si possono confrontare direttamente.

AdamW {cite}`loshchilov2019decoupled` applica invece il decadimento
direttamente ai pesi, $\theta \leftarrow \theta(1 - \eta\lambda)$, fuori dalla
normalizzazione. Con $\eta = 0{,}01$ e $\lambda = 10^{-4}$ si ottiene un
fattore $1 - 10^{-6}$ per passo, e nei $570$ passi dell'addestramento ($30$
epoche da $19$ batch) i pesi cambiano di meno di un millesimo: per questo AdamW
con $10^{-4}$ dà praticamente gli stessi numeri del modello senza
regolarizzazione. Il fatto che ad AdamW serva un $\lambda$ circa mille volte
più grande per ottenere un effetto paragonabile a quello di Adam con $10^{-4}$
indica l'ordine di grandezza di $\sqrt{\hat{v}}$ sui gradienti degli embedding,
circa $10^{-3}$. Chi vuole applicare la formula alla lettera scrive la penalità
dentro la loss, sui soli parametri del batch e senza $\mu$; AdamW elimina il
terzo scostamento, ma lascia i primi due e la differenza di scala.

`````

Su MovieLens il procedimento è lo stesso, con due avvertenze. La prima è che i
nostri voti finti nascono da una formula, e una formula è ripetibile: calcolata
due volte, dà sempre lo stesso voto. Con i voti veri questo non accade, perché
la stessa persona, votando di nuovo lo stesso film a distanza di mesi, non dà
sempre le stesse stelle, e nessun modello può prevedere quell'oscillazione. Sui
dati veri esiste quindi una soglia sotto la quale l'errore non scende, per
quanto si migliori il modello. Nel nostro esempio quella fonte di errore non
c'è, e con essa manca la soglia. La seconda avvertenza riguarda la sparsità: la
tabella vera è più vuota della nostra, e quelle dei dataset più grandi lo sono
molto di più, quindi gli errori che si ottengono su MovieLens non sono questi.

## Dove il collaborativo si ferma

Il filtraggio collaborativo usa soltanto la matrice delle interazioni, e da
questo dipendono due suoi limiti: la partenza a freddo e il bias di popolarità.
[Nessuno dei due si elimina con un modello migliore addestrato sugli stessi
dati: servono informazioni esterne alla matrice, oppure
l'esplorazione]{.pt-matita}.

`````{tab} Elementare

Il primo limite riguarda i nuovi arrivati. Il nuovo iscritto è un perfetto
sconosciuto, e il libraio che consiglia in base agli acquisti passati, davanti a
chi non ha mai comprato nulla, resta muto. Lo stesso vale per un film appena
uscito: finché nessuno lo vota non somiglia a niente, e nessun sistema
collaborativo può consigliarlo. Servirebbe sapere che film è (il genere, gli
attori, la trama), ma questa è l'informazione che il filtraggio collaborativo
non guarda. È il problema della **partenza a freddo** (*cold start*). Per questo
le piattaforme ti riempiono di domande al momento dell'iscrizione («scegli tre
titoli che ti piacciono»): stanno raccogliendo, con poca fatica, le prime celle
della tua riga.

Finché quelle celle non ci sono, la scheda di chi è appena arrivato non contiene
niente che lo riguardi, e dal confronto fra le schede non esce niente di
personale: resta soltanto quanto quel film piace in generale, cioè una
classifica identica per chiunque. Visto che il sistema mostra comunque questa
classifica, conviene prepararla con cura, mettendo in cima i titoli che
piacciono a tutti. Anche qui, però, i pochi voti ingannano: un film con due voti
entusiasti sembra amatissimo per la stessa ragione per cui due persone con un
solo film in comune sembrano identiche. La classifica deve quindi tenere conto
anche di quante persone hanno votato.

Il secondo limite è la dittatura della popolarità. I film con moltissimi voti
entrano nelle previsioni di tutti, vengono consigliati spesso e così raccolgono
altri voti, in un circolo che si alimenta da solo. Il capolavoro di nicchia con
dodici voti entusiasti resta invisibile, eppure è il titolo che il tuo amico
cinefilo ti avrebbe messo in mano. Si può rimediare costringendo la lista a fare
posto ai titoli poco visti, ma il rimedio ha un costo: qualche consiglio
azzeccato in meno fra quelli che avresti guardato comunque. Fin dove spingersi
lo decide chi progetta il sistema.

La popolarità, però, non è soltanto un difetto: consigliare a tutti i titoli più
visti, senza sapere niente di nessuno, è una strategia che i sistemi sofisticati
non sempre riescono a battere. Chi presenta un sistema nuovo e non lo confronta
con quella lista evita la domanda più semplice: di quanto il sistema faccia
meglio di così.

`````

`````{tab} Superiore

**Partenza a freddo.** L'embedding di un utente o di un oggetto senza
interazioni non compare in nessun termine della somma, e quindi nulla lo
determina. Con la SGD sulle sole triple resta al valore di inizializzazione;
con un decadimento dei pesi, o con un ALS che regolarizza con
$\lambda\,\mathbf{I}$, finisce a zero (con il peso $\lambda\,n_u$, invece, per
$n_u = 0$ il sistema è singolare). In nessuno dei due casi il modello
collaborativo puro ha un canale da cui ricevere informazione su quell'utente o
su quell'oggetto. I rimedi richiedono perciò informazioni o strumenti esterni
al filtraggio collaborativo. Da un lato ci sono i modelli *content-based* o
ibridi, che inizializzano l'embedding dai metadati (genere, cast, descrizione,
per gli oggetti) o da questionari e dati demografici (per gli utenti).
Dall'altro ci sono le strategie di esplorazione, che mostrano l'oggetto nuovo a
qualcuno per raccogliere interazioni mirate nei primi giorni di vita. Queste
ultime ricadono nel problema dei {doc}`bandit a più
braccia </ReinforcementLearning/banditi>`: UCB, il Thompson sampling e LinUCB,
una versione contestuale di UCB con cui Li e colleghi sceglievano le notizie da
proporre {cite}`li2010contextual`.

In attesa che una di queste strategie abbia effetto, il ripiego standard è la
classifica dei titoli più popolari, una scelta meno rozza di quanto sembri. Per
un utente di cui non si sa nulla il termine $\mathbf{p}_u^\top \mathbf{q}_i$ è
rumore attorno allo zero, o è esattamente zero se l'embedding è finito a zero,
e del modello resta soltanto $\mu + b_i$: un ordinamento per gradimento medio
del titolo, diverso da quello per numero di interazioni ma anch'esso uguale per
tutti. Il sistema propone quindi già una classifica non personalizzata, e
conviene costruirla di proposito e renderla robusta, perché $b_i$ stimato su
una manciata di voti è esposto allo stesso rischio della similarità calcolata
su due film in comune.

**Bias di popolarità.** La distribuzione delle interazioni è a coda lunga, e
l'obiettivo di minimizzare l'errore medio concentra la capacità del modello
sulla testa della distribuzione, dove stanno quasi tutti i termini della somma.
Il circuito di retroazione (*feedback loop*) descritto nella panoramica fa il
resto: più esposizione porta più interazioni, e più interazioni portano più
esposizione. Le contromisure (ripesare le coppie per propensità inversa,
penalizzare la popolarità nel punteggio, imporre quote di diversità nella lista
finale) rendono il sistema più equo verso la coda sacrificando qualche punto di
accuratezza sulla testa, e il punto in cui fermarsi è un compromesso da
scegliere. Popolarità e propensità, però, si stimano di solito dalla matrice
stessa, e per questo tali contromisure attenuano il bias senza eliminarlo: sui
titoli mai mostrati a nessuno le informazioni possono venire soltanto
dall'esterno della matrice o dall'esplorazione.

La popolarità, tuttavia, non è soltanto una patologia. Raccomandare i titoli più
popolari significa ordinare gli oggetti secondo
$s(u, i) = \lvert\{v \in \mathcal{U} : (v, i) \in \mathcal{K}\}\rvert$, il
numero di utenti che hanno interagito con $i$: il punteggio è lo stesso per
tutti, e dalla lista si tolgono gli oggetti che $u$ ha già visto. Pur senza
personalizzazione e con zero parametri appresi, in alcuni confronti è una
baseline difficile da battere: nel riesame di Ferrari Dacrema e colleghi, su un
dataset superava tutti i metodi in gara {cite}`dacrema2019are`. Per questo è la
prima riga da cercare in una tabella di confronto: il margine con cui un metodo
la supera misura quanto vale la personalizzazione, e senza quella riga il
confronto non lo dice.

`````

Nessuno dei due limiti si supera restando dentro la matrice dei voti. La
{doc}`raccomandazione neurale <raccomandazione-neurale>` comincia sostituendo il
prodotto scalare con una rete neurale: la sostituzione non risolve nessuno dei
due limiti, ma aiuta a capire quanto vale il prodotto scalare. Poi allarga i
dati dalla matrice al grafo, che per la partenza a freddo offre qualche rimedio.

`````{tab} Elementare

```{admonition} Da ricordare
:class: important
- Il filtraggio collaborativo traduce in un calcolo il gesto di «chiedere
  all'amico giusto»: prevede i gusti di una persona dai giudizi di chi le
  somiglia (oppure dai voti che lei stessa ha dato a film votati in modo
  simile), e guarda soltanto la tabella dei voti, senza sapere nulla di trama,
  genere o regista.
- La fattorizzazione riassume ogni persona e ogni film in una scheda di poche
  manopole, e prevede il voto confrontando le due schede voce per voce, con due
  correzioni: quanto quella persona tende a votare alto e quanto quel film è
  apprezzato in generale. Nessuno sceglie le manopole: le trova l'algoritmo a
  partire dai soli voti già dati (le celle vuote sono incognite, non zeri).
  Questo vale finché le persone votano: dove si sa soltanto che cosa uno ha
  aperto, la casella vuota smette di essere un'incognita e diventa l'unico
  segnale negativo, accompagnato da un numero che dice quanto ci si crede.
- In PyTorch il modello è fatto di due tabelle di schede e di un confronto voce
  per voce: poche righe di codice, che realizzano la stessa idea che al Netflix
  Prize superò i metodi a vicini.
- L'errore va misurato sui voti messi da parte, non su quelli con cui il modello
  si è addestrato: nell'esempio vale $0{,}35$ sui primi e $0{,}014$ sui
  secondi, e soltanto lo $0{,}35$ dice se il modello ha imparato davvero o si è
  limitato a memorizzare.
- Un freno impedisce all'algoritmo di imparare i voti a memoria, e si regola sui
  voti messi da parte: troppo allentato lascia memorizzare, troppo stretto
  spegne le manopole. Lo stesso numero scritto nel codice frena in modo molto
  diverso secondo l'ottimizzatore.
- Restano due limiti. Il primo è la partenza a freddo: di chi è appena arrivato
  non si sa nulla, e il libraio che consiglia in base agli acquisti passati
  resta muto (nell'attesa, la scelta migliore è mostrare i titoli che piacciono
  a tutti). Il secondo è la dittatura della popolarità: i titoli già molto
  votati vengono consigliati sempre più spesso, e il capolavoro di nicchia con
  dodici voti entusiasti resta invisibile. La popolarità, però, è insieme la
  patologia e un avversario che i sistemi sofisticati non sempre riescono a
  battere.
```

`````

`````{tab} Superiore

```{admonition} Da ricordare
:class: important
- Il filtraggio collaborativo prevede i gusti di un utente dai giudizi degli
  utenti simili (o da quelli sugli oggetti simili), usando soltanto la matrice
  dei voti, senza alcuna informazione sui contenuti.
- La fattorizzazione di matrici comprime la matrice in fattori latenti,
  $\hat{r}_{ui} = \mu + b_u + b_i + \mathbf{p}_u^\top \mathbf{q}_i$, con una
  loss MSE regolarizzata sui soli voti osservati. La restrizione ai voti
  osservati vale per il feedback esplicito: per il feedback implicito il metodo
  canonico (iALS) somma su tutte le celle e le distingue con un peso di
  confidenza.
- In PyTorch il modello è composto da quattro `nn.Embedding` (due per i vettori
  latenti, due per i bias), da un parametro per la media globale e da un
  prodotto scalare: poche righe, per la famiglia di modelli che al Netflix
  Prize superò i metodi a vicini. Con quasi un parametro per voto, l'MSE di
  addestramento non misura la generalizzazione: nell'esempio l'MSE vale
  $0{,}014$ sui voti visti, contro $0{,}35$ su quelli tenuti da parte.
- La regolarizzazione $L_2$ si calibra sui voti tenuti da parte: con Adam e
  `weight_decay` $10^{-4}$ l'MSE scende in media da $0{,}446$ a $0{,}315$,
  mentre con $10^{-2}$ gli embedding vanno a zero e il modello smette di
  personalizzare. In Adam il `weight_decay` passa per la normalizzazione dei
  momenti e non coincide con la penalità della formula: AdamW, che lo applica
  direttamente ai pesi, a parità di valore regolarizza circa mille volte meno.
- I limiti strutturali sono la partenza a freddo (*cold start*) e il bias di
  popolarità. Senza interazioni il termine personalizzato è rumore e resta
  $\mu + b_i$, cioè una classifica per gradimento medio uguale per tutti, che
  conviene scegliere apposta e rendere robusta; con il bias di popolarità la
  coda lunga resta invisibile. La popolarità è insieme la patologia, una
  baseline che non tutti i metodi pubblicati battono, e la riga di confronto che
  dice quanto vale la personalizzazione.
```

`````
