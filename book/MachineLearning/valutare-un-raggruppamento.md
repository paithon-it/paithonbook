---
titolo_ricerca: "Valutare un clustering quando manca la risposta giusta"
descrizione: "Come si giudica un raggruppamento senza risposte corrette: indici
  interni ed esterni, stabilità del risultato e perché nessun algoritmo è
  neutro."
---
# Quando non c'è una risposta giusta: valutare un raggruppamento

Plutone non è più considerato un pianeta da quando lo ha stabilito un voto per
alzata di mano, all'assemblea generale dell'Unione Astronomica Internazionale, a
Praga, nell'estate del 2006. La risoluzione fissava tre criteri: un pianeta deve
orbitare attorno al Sole, essere abbastanza massiccio da avere assunto da sé una
forma tondeggiante, e aver ripulito la propria orbita dagli altri corpi. Plutone
non soddisfaceva il terzo.

Si arrivò al voto anche se le misure erano note a tutti e nessuno le contestava.
Mancava un accordo sul criterio con cui raggruppare in famiglie gli oggetti del
sistema solare: i criteri ragionevoli erano più d'uno, e portavano a risposte
diverse. Con tutti e tre i criteri, ad esempio, i pianeti sono otto; senza il
terzo diventano tredici o più. Nessuna delle due classificazioni è sbagliata,
perché sono due modi diversi di suddividere la stessa collezione di oggetti, e a
scegliere fra le due è stata una comunità, non un dato.

I quattro metodi di raggruppamento di {doc}`Riduzione e clustering
<riduzione-clustering>` ($k$-means, DBSCAN, clustering gerarchico, misture
gaussiane) lasciano aperta la domanda più difficile: come si valuta un
raggruppamento? In un problema supervisionato si confronta la predizione con
l'etichetta e si contano gli errori. Nel clustering, di solito, [non esiste una
risposta giusta, e non perché sia andata perduta: non c'è mai
stata]{.pt-matita}. Anche quando un'etichetta c'è (nei dati di prova, o tenuta
da parte per la valutazione finale), il raggruppamento che l'etichetta descrive
non è l'unico sensato, perché ciò che è sensato dipende dal criterio con cui si
stabilisce che due punti si somigliano.

## Due domande diverse, due famiglie di indici

Gli indici con cui si giudica un raggruppamento si dividono in due famiglie,
secondo le informazioni di cui dispongono. Gli **indici esterni** confrontano la
partizione trovata con una partizione di riferimento, quando questa esiste; gli
**indici interni** usano soltanto i dati e la partizione, e misurano quanto i
gruppi sono compatti al loro interno e separati fra loro.

`````{tab} Elementare

C'è una biblioteca da riordinare, e ci sono tre bibliotecari: il primo dispone i
libri per genere, il secondo per epoca, il terzo per lingua. Ne escono tre
scaffalature diverse, e nessuno ha sbagliato, perché ciascuno ha risposto a una
domanda diversa. A te tocca dare un voto ai loro lavori, e come darlo dipende
da una cosa sola: se qualcuno, in quella stanza, conosce già la risposta.

A volte qualcuno la conosce. Il direttore sa che i libri andavano divisi per
genere, e mentre i bibliotecari lavorano tiene in tasca l'elenco giusto; lo tira
fuori solo al momento del voto, per confrontarlo con le scaffalature. Gli indici
che fanno questo confronto guardano fuori dagli scaffali, verso una risposta
nota, e per questo si chiamano esterni.

Il più antico di questi indici esamina i libri a coppie. Prendi due
scaffalature, ad esempio quella di un bibliotecario e l'elenco del direttore,
scegli due libri, il Calvino e l'Ovidio, e fai a entrambe la stessa domanda:
questi due libri stanno insieme o separati? Se le due risposte coincidono, la
coppia conta come un accordo, e la frazione delle coppie in accordo è
l’**indice di Rand**.

Ora prova a ingannare l'indice. Due bibliotecari che dispongono i libri sui
ripiani a caso, senza leggerne i titoli, vanno d'accordo su moltissime coppie.
Se i ripiani sono tanti, infatti, due libri presi a caso finiscono quasi sempre
su ripiani diversi in tutte e due le scaffalature, e per l'indice di Rand anche
una coppia separata da entrambi è un accordo. Per questo l'indice si corregge:
si toglie l'accordo che due sistemazioni casuali otterrebbero comunque, e si
misura quanto il bibliotecario ha guadagnato davvero rispetto al caso. Se il
caso arriva già a un accordo di $0{,}9$ e il bibliotecario a $0{,}95$, lui ha
guadagnato metà di quello che restava da guadagnare: $(0{,}95-0{,}9)/(1-0{,}9) =
0{,}5$. L'indice corretto in questo modo è l’**ARI** (*Adjusted Rand Index*,
indice di Rand aggiustato): vale $1$ per due scaffalature identiche e, in media,
zero per due sistemazioni casuali.

L’**NMI** (*Normalized Mutual Information*, informazione mutua normalizzata)
pone una domanda diversa: se sai su quale ripiano sta il Calvino nella prima
scaffalatura, quanto sai già di dove sta nella seconda? Anche l'NMI vale $1$ per
due scaffalature identiche, ma per due sistemazioni casuali con tanti ripiani
piccoli resta un po’ sopra lo zero; per questo ne esiste una versione corretta
allo stesso modo, l'AMI.

Nessuno di questi indici tiene conto dei cartellini dei ripiani: il «ripiano 1»
di un bibliotecario e quello di un altro non hanno niente in comune, e conta
soltanto quali libri stanno insieme.

Il caso che si incontra davvero è l'altro: hai appena ereditato la biblioteca, e
nessuno conosce la risposta. Non resta che guardare gli scaffali e chiedersi se
i libri di uno stesso ripiano si somigliano fra loro e se i ripiani si
distinguono l'uno dall'altro. Un indice che usa solo queste informazioni si dice
interno, e il più noto è la silhouette, già incontrata in {doc}`Riduzione e
clustering <riduzione-clustering>`.

Per calcolarla prendi un libro e misuri due distanze medie: quella dai compagni
del suo ripiano, cioè quanto il libro è diverso da loro, e quella dai libri del
ripiano più vicino. Poi sottrai la prima dalla seconda e dividi il risultato per
la più grande delle due. Ad esempio, un libro che dista in media $2$ dai
compagni e $6$ dai libri del ripiano vicino ottiene $(6-2)/6 \approx 0{,}67$; un
libro che dista $5$ dai compagni e $4$ da quelli del ripiano vicino ottiene
$(4-5)/5 = -0{,}2$, e il segno negativo dice che starebbe meglio sull'altro
ripiano. La media su tutti i libri è la silhouette dell'intera scaffalatura. Con
un ripiano solo, però, non ci sono libri di altri ripiani e il calcolo non si
può fare. È il primo difetto della silhouette: non potrà mai consigliarti di
lasciare tutti i libri insieme.

Il secondo difetto è che [la silhouette premia sempre lo stesso tipo di
scaffale: il mucchio tondo e ben distanziato]{.pt-matita}. Una saga lunga,
invece, forma una fila: ogni volume somiglia al successivo, mentre il primo e
l'ultimo non si somigliano affatto, e in un punto la fila passa accanto a quella
di un'altra saga. In quel punto un volume è più vicino, in media, ai libri della
fila accanto che al resto della propria saga, che si allunga lontano da lui. La
silhouette lo giudica quindi mal collocato, e insieme a lui boccia una
scaffalatura che era giusta.

Per confrontare due bibliotecari che fanno entrambi mucchi tondi, la silhouette
resta un buon arbitro. Se invece la si usa per scegliere fra criteri diversi,
premia il criterio che produce gli scaffali tondi che piacciono a lei, e lo
premia con un margine netto.

`````

`````{tab} Superiore

Gli indici interni valutano una partizione usando solo i dati $\mathbf{X}$ e le
etichette assegnate, e ciascuno quantifica, in una forma propria, il rapporto
fra la coesione dei gruppi e la loro separazione. Consideriamo per prima la
silhouette media,

$$
\bar{s} = \frac{1}{m}\sum_{i=1}^{m}
\frac{b_i - a_i}{\max(a_i,\, b_i)} ,
$$

dove $a_i$ è la distanza media del punto $i$ dagli altri punti del suo gruppo
(la coesione) e $b_i$ è la distanza media dai punti del più vicino fra gli altri
gruppi (la separazione). La silhouette del singolo punto si avvicina a $+1$
quando il punto è collocato molto meglio nel suo gruppo che in quello più
vicino, e vale esattamente $+1$ solo se $a_i = 0$. Vale invece $0$ quando il
punto sta sul confine fra i due gruppi, ed è minore di zero quando starebbe
meglio nell'altro gruppo {cite}`rousseeuw1987silhouettes`.

Gli altri due indici di uso frequente si calcolano a partire dai centroidi, con
un costo lineare nel numero $m$ dei punti, mentre la silhouette ha un costo
quadratico, perché richiede le distanze fra tutte le coppie di punti. Il primo,
l'indice di **Calinski–Harabasz** {cite}`calinski1974dendrite`, è

$$
\mathrm{CH} = \frac{\operatorname{tr}(\mathbf{B})/(k-1)}{\operatorname{tr}(\mathbf{W})/(m-k)},
$$

dove $\operatorname{tr}(\mathbf{W}) = \sum_j\sum_{i\in
C_j}\lVert\mathbf{x}_i-\boldsymbol{\mu}_j\rVert^2$ è la dispersione all'interno
dei gruppi, cioè l'inerzia di $k$-means, e $\operatorname{tr}(\mathbf{B}) =
\sum_j|C_j|\,\lVert\boldsymbol{\mu}_j-\boldsymbol{\mu}\rVert^2$ è la dispersione
fra i gruppi; $\boldsymbol{\mu}_j$ è il centroide del gruppo $C_j$ e
$\boldsymbol{\mu}$ la media di tutti i punti. Si noti che senza i due fattori di
normalizzazione il rapporto crescerebbe sempre con $k$. Il secondo, l'indice di
**Davies–Bouldin** {cite}`davies1979cluster`, è

$$
\mathrm{DB} = \frac{1}{k}\sum_{j=1}^{k}\max_{l\neq j}\frac{\delta_j+\delta_l}{\lVert\boldsymbol{\mu}_j-\boldsymbol{\mu}_l\rVert},
$$

dove $\delta_j$ è la distanza media dei punti del gruppo $j$ dal suo centroide.
Per ogni gruppo si considera il gruppo che gli somiglia di più, cioè quello che
rende massimo il rapporto fra la somma delle due dispersioni e la distanza dei
centroidi; l'indice è la media di questi rapporti massimi su tutti i gruppi.

I tre indici presuppongono la stessa nozione geometrica di qualità: premiano i
gruppi compatti, convessi e ben distanziati. La silhouette e il
Calinski–Harabasz crescono quanto più i gruppi hanno queste qualità, mentre il
Davies–Bouldin, il solo dei tre da minimizzare, diminuisce. Nessuno dei tre è
definito per $k = 1$, e quindi nessuno può indicare che nei dati non ci sono
gruppi; per chiedersi se i gruppi ci sono si usa la *gap statistic*
{cite}`tibshirani2001estimating`, che confronta l'inerzia della partizione con
quella di dati privi di struttura.

Su geometrie non convesse, però, compattezza e separazione non coincidono con la
qualità della partizione, e [gli indici favoriscono i gruppi compatti e
convessi, cioè quelli che $k$-means tende a produrre]{.pt-matita}. In altri
termini, gli indici fanno la stessa ipotesi di un particolare algoritmo. Se li
si usa per scegliere fra algoritmi con ipotesi diverse, tendono a premiare
quello che parte dalla loro stessa ipotesi; fra partizioni che la condividono,
come $k$-means a $k$ diversi o Ward contro $k$-means, sono il metro giusto.

Per le forme non convesse esistono indici interni costruiti su un'altra ipotesi,
secondo cui un gruppo è una regione densa di punti. Il più usato è il DBCV
(*Density-Based Clustering Validation*) {cite}`moulavi2014dbcv`, che per ogni
gruppo confronta la regione meno densa al suo interno con la regione più densa
fra quelle che lo separano dagli altri gruppi. L'indice assume valori fra $-1$ e
$1$ e va massimizzato. Nemmeno il DBCV è neutro: è il metro giusto per chi
raggruppa in base alla densità, come la silhouette lo è per $k$-means.

Gli indici esterni, invece, confrontano la partizione ottenuta $C$ con una
partizione nota $T$. Il capostipite è l’**indice di Rand**
{cite}`rand1971objective`, definito come la frazione delle $\binom{m}{2}$ coppie
di punti su cui le due partizioni concordano, cioè le coppie che entrambe
tengono nello stesso gruppo o che entrambe separano,

$$
\mathrm{RI} = \frac{n_{\text{ins}} + n_{\text{sep}}}{\binom{m}{2}},
$$

dove $n_{\text{ins}}$ è il numero di coppie tenute insieme da entrambe le
partizioni e $n_{\text{sep}}$ il numero di coppie separate da entrambe (le
lettere $a$, $b$ e $s$ sono già occupate dalla silhouette).

L'indice di Rand ha un difetto grave: sul caso nullo di due partizioni casuali
non vale zero, e la sua linea di base non è nemmeno costante, perché dipende dal
numero di gruppi delle due partizioni. Due etichettature casuali, infatti,
concordano su tutte le coppie che entrambe separano, e più le partizioni sono
fini, più coppie separano; per questo $\mathrm{RI}$ sale verso $1$ per un puro
effetto di conteggio. Il rimedio è l’Adjusted Rand Index di Hubert e Arabie
{cite}`hubert1985comparing`, che sottrae all'indice il suo valore atteso sotto
un modello di permutazione casuale e poi normalizza il risultato:

$$
\mathrm{ARI} = \frac{\mathrm{RI} - \mathbb{E}[\mathrm{RI}]}
                    {\max(\mathrm{RI}) - \mathbb{E}[\mathrm{RI}]},
$$

dove $\max(\mathrm{RI})$ vale $1$. Questo valore è un limite superiore, più che
il massimo raggiungibile: quando la numerosità dei gruppi non è la stessa
nelle due partizioni, l'indice non lo raggiunge. Indicata con $n_{ij}$ la
tabella di contingenza (il numero di punti che stanno nel gruppo $i$ di $C$ e
nel gruppo $j$ di $T$), e con $u_i$ e $v_j$ i suoi totali di riga e di colonna,
l'indice si scrive

$$
\mathrm{ARI} = \frac{\sum_{ij}\binom{n_{ij}}{2} - t}
{\tfrac12\bigl[\sum_i\binom{u_i}{2} + \sum_j\binom{v_j}{2}\bigr] - t},
\qquad
t = \frac{\sum_i\binom{u_i}{2}\,\sum_j\binom{v_j}{2}}{\binom{m}{2}},
$$

dove $t$ è il numero atteso di coppie tenute insieme da entrambe le partizioni
sotto il modello di permutazione, e il primo termine del denominatore è il
limite superiore $1$ espresso in numero di coppie. L'indice vale $1$ per
l'accordo perfetto, $0$ in media sul caso nullo, e può essere negativo quando
l'accordo è peggiore di quello dovuto al caso.

L'alternativa che viene dalla teoria dell'informazione è l’**informazione mutua
normalizzata** (*Normalized Mutual Information*, NMI),

$$
\mathrm{NMI}(C,T) = \frac{I(C;T)}{\tfrac12\big[H(C)+H(T)\big]},
\qquad
I(C;T) = \sum_{ij}\frac{n_{ij}}{m}\log\frac{m\,n_{ij}}{u_i\,v_j},
$$

dove $H$ è l'entropia delle frequenze dei gruppi. Al denominatore scikit-learn
usa per impostazione predefinita la media aritmetica delle due entropie; altre
versioni usano la media geometrica o il massimo, per cui i valori ottenuti con
versioni diverse non sono confrontabili. L'NMI vale $1$ per l'accordo perfetto,
ma sul caso nullo non vale $0$, e il suo valore cresce con il numero di gruppi.
La versione corretta per il caso, l'AMI (*Adjusted Mutual Information*), sottrae
il valore atteso sotto il modello di permutazione, come fa l'ARI
{cite}`vinh2010information`.

Osserviamo infine che Rand, ARI e NMI sono invarianti rispetto alla permutazione
delle etichette. È una proprietà indispensabile, perché il «gruppo 0» di un
algoritmo e il «gruppo 0» di un altro non hanno niente in comune. Rand e ARI la
ottengono contando le coppie di punti tenute insieme o separate, che non
dipendono dai nomi dei gruppi; NMI e AMI la ottengono misurando quanta
informazione una partizione fornisce sull'altra.

`````

## Il caso in cui l'indice interno boccia la risposta giusta

Come banco di prova usiamo le due lune di {doc}`Riduzione e clustering
<riduzione-clustering>`, dove si sa già quale metodo ha ragione: $k$-means le
separa con un confine rettilineo e sbaglia, mentre DBSCAN segue la densità dei
punti e ricostruisce le due forme. Accanto alla silhouette media stampiamo anche
la quota di punti con silhouette negativa.

```python
import numpy as np
from sklearn.cluster import DBSCAN, KMeans
from sklearn.datasets import make_moons
from sklearn.metrics import (adjusted_rand_score, normalized_mutual_info_score,
                             rand_score, silhouette_samples, silhouette_score)

X, vero = make_moons(n_samples=600, noise=0.06, random_state=0)
km = KMeans(n_clusters=2, n_init=10, random_state=0).fit_predict(X)
db = DBSCAN(eps=0.2, min_samples=5).fit_predict(X)   # qui nessun punto va a rumore

print(f"{'':12}{'silhouette':>12}{'s<0':>8}{'Rand':>8}{'ARI':>8}{'NMI':>8}")
for nome, e in (("k-means", km), ("DBSCAN", db)):
    negativi = (silhouette_samples(X, e) < 0).mean()   # quota con s < 0
    print(f"{nome:12}{silhouette_score(X, e):12.3f}{negativi:8.3f}"
          f"{rand_score(vero, e):8.3f}{adjusted_rand_score(vero, e):8.3f}"
          f"{normalized_mutual_info_score(vero, e):8.3f}")

# quanto vale il "niente"? due etichettature tirate a caso, confrontate fra loro
r = np.random.default_rng(0)
print("\ndue etichettature a caso, quanto si somigliano:")
for k in (2, 5, 20):
    grezzi, aggiustati, nmi = [], [], []
    for _ in range(200):
        a, b = r.integers(0, k, 600), r.integers(0, k, 600)
        grezzi.append(rand_score(a, b))
        aggiustati.append(adjusted_rand_score(a, b))
        nmi.append(normalized_mutual_info_score(a, b))
    print(f"  con {k:2d} gruppi ciascuna:  Rand {np.mean(grezzi):.3f}"
          f"   ARI {np.mean(aggiustati):+.4f}   NMI {np.mean(nmi):.3f}")
```

```text
              silhouette     s<0    Rand     ARI     NMI
k-means            0.486   0.003   0.628   0.255   0.194
DBSCAN             0.331   0.162   1.000   1.000   1.000

due etichettature a caso, quanto si somigliano:
  con  2 gruppi ciascuna:  Rand 0.500   ARI +0.0003   NMI 0.001
  con  5 gruppi ciascuna:  Rand 0.680   ARI -0.0003   NMI 0.008
  con 20 gruppi ciascuna:  Rand 0.905   ARI -0.0001   NMI 0.119
```

L'indice interno e quelli esterni danno verdetti opposti. Secondo ARI e NMI, che
conoscono la risposta giusta, DBSCAN ha ricostruito le due lune alla perfezione:
entrambi valgono $1{,}000$, perché la partizione di DBSCAN coincide con quella
vera. La silhouette dà $0{,}331$ a DBSCAN e $0{,}486$ a $k$-means: chi
giudicasse con la silhouette sceglierebbe il metodo che ha sbagliato, e con un
margine netto.

La silhouette, infatti, risponde a un'altra domanda. Per i punti vicini alla
punta di una luna, l'altra luna è in media più vicina del resto della loro, che
si allunga fino all'estremità opposta della curva. Per quei punti $b_i$ (la
distanza media dalla luna vicina) è quindi minore di $a_i$ (la distanza media
dal resto della propria luna), e $s_i < 0$ anche se l'assegnazione è giusta. Con
la partizione di DBSCAN, che è quella vera, questo accade al $16\%$ dei punti
(la colonna `s<0`), contro lo $0{,}3\%$ con la partizione di $k$-means.

In generale, [un indice interno pone una domanda geometrica, quella della
compattezza e della separazione dei gruppi, e va usato solo quando è questa la
domanda che interessa]{.pt-matita}.

Nell'esperimento DBSCAN non assegna nessun punto al rumore. Quando lo fa,
scikit-learn tratta l'etichetta $-1$ come un gruppo qualsiasi, e per l'ARI
tutti i punti di rumore formano allora un gruppo unico.

Il confronto fra etichettature casuali riguarda l'indice di Rand, e mostra
perché nella sua forma grezza non va usato. Le due etichettature sono estratte a
caso e confrontate fra loro: sono due raggruppamenti privi di qualunque
informazione sui dati. Con due gruppi per ciascuna il Rand vale $0{,}500$, con
cinque $0{,}680$, con venti $0{,}905$. Su una scala che arriva a $1$, il puro
caso ottiene dunque $0{,}9$, purché i gruppi siano tanti e piccoli, e chi legge
quel numero pensa di aver quasi indovinato. La ragione è aritmetica: due
partizioni fini separano quasi tutte le coppie, e il Rand conta come accordo
anche il fatto che entrambe abbiano separato una coppia.

Sulle stesse etichettature l'ARI vale $+0{,}0003$, $-0{,}0003$ e $-0{,}0001$,
cioè resta fermo sullo zero, qualunque sia il numero di gruppi. Il Rand cade
nello stesso inganno dell'accuratezza su classi sbilanciate: qui le coppie
separate da entrambe le partizioni hanno il ruolo della classe dominante. La
correzione è la stessa del kappa di Cohen, discusso nella forma pesata in
{doc}`Valutare un modello <metriche>`: si sottrae l'accordo che si otterrebbe
per caso e si divide per l'accordo che resta da guadagnare. Da qui viene
l'aggettivo *aggiustato*.

L'NMI ha un comportamento intermedio: vale $0{,}001$ con due gruppi e $0{,}008$
con cinque, ma sale a $0{,}119$ con venti, ed è per questo che ne esiste una
versione aggiustata, l'AMI.

## Senza risposta giusta: chiedere se il raggruppamento tiene

Resta il caso che si incontra nella pratica, quello in cui l'etichetta non c'è e
un indice interno non basta. Per questo caso c'è una terza via, che non misura
la qualità del raggruppamento ma la sua **riproducibilità**.

`````{tab} Elementare

L'idea è mettere alla prova il bibliotecario due volte. Dagli metà dei libri,
scelti a caso, digli quanti ripiani usare e fagli sistemare gli scaffali. Poi
dagli un'altra metà, estratta a caso anche questa senza guardare la prima, e
fagli rifare il lavoro con lo stesso numero di ripiani. Alcuni libri gli sono
capitati in mano entrambe le volte, ed è su questi che si fa il confronto.

Se il criterio che il bibliotecario usa sta davvero nei libri, le due volte li
avrà sistemati allo stesso modo; se invece si sta inventando le categorie, i due
lavori saranno diversi. A dire quanto le due sistemazioni vanno d'accordo è
l'ARI, l'indice a coppie costruito apposta per confrontare due scaffalature.

Una prova sola dice poco, perché due metà possono andare d'accordo per fortuna.
Per questo la prova si ripete molte volte, ogni volta con altre metà, e si
guarda il risultato nel suo insieme.

La prova non richiede di sapere niente della risposta giusta, e serve
soprattutto a decidere quanti gruppi cercare, cioè quanti ripiani chiedere. Il
numero buono dovrebbe superarla, mentre un numero sbagliato dovrebbe produrre
scaffalature che cambiano ogni volta che cambiano i libri.

Un numero sbagliato, però, può superare la prova lo stesso. Se ad esempio i
libri sono di quattro generi e chiedi due ripiani, il bibliotecario deve unire i
generi a due a due; se un modo di unirli è nettamente il più comodo, lo sceglie
ogni volta, e le due prove vanno d'accordo anche se due ripiani sono troppo
pochi.

A volte il numero sbagliato si riconosce guardando, oltre a quanto le prove
vanno d'accordo in media, se vanno d'accordo tutte le volte. Quando due modi di
unire i generi sono ugualmente comodi, ogni tanto le due metà ne scelgono due
diversi, e il disaccordo tradisce il numero sbagliato. Se invece il modo più
comodo è uno solo, le metà vanno sempre d'accordo, e la prova non si accorge
dell'errore. La prova serve dunque a scartare i numeri che non reggono, e non a
scegliere il più stabile.

`````

`````{tab} Superiore

La **stabilità** (*stability*), usata come criterio di selezione, formalizza
l'idea di riproducibilità. Si estraggono due sottocampioni $S_1, S_2 \subset
\mathbf{X}$, si adatta a ciascuno l'algoritmo con $k$ gruppi, si predicono le
etichette dei punti di $S_1 \cap S_2$ e si misura l'accordo fra le due
assegnazioni con un indice esterno: l'ARI, costruito appunto per confrontare due
partizioni. Mediando i risultati su più estrazioni si ottiene
$\mathrm{stab}(k)$, e si sceglie il $k$ che la rende massima.

Il criterio ha tuttavia un limite, stabilito da un teorema. Si consideri un
$k$-means che trovi il minimo globale dell'inerzia. Se quel minimo è unico, la
stabilità tende a $1$ al crescere dei dati qualunque sia $k$, giusto o
sbagliato; scende sotto $1$ solo quando, a causa di una simmetria dei dati, i
minimi equivalenti sono più d'uno {cite}`bendavid2006sober`. La stabilità va
quindi letta come un vincolo, che scarta i $k$ instabili, e non come una
funzione da massimizzare alla cieca.

Si noti che il teorema presuppone due condizioni: un algoritmo che trova
l'ottimo globale, e una misura di instabilità senza alcun riscalamento. Shamir e
Tishby mostrano che, se la misura si riscala nel modo giusto rispetto al numero
di esempi, la stabilità di $k$-means conserva il suo potere discriminante anche
per campioni molto grandi {cite}`shamir2008model`.

`````

```python
import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score

r = np.random.default_rng(0)
# quattro gruppi ben separati: la risposta giusta, che l'algoritmo non sa, è 4
X = np.vstack([r.normal(c, 0.55, (200, 2)) for c in ([0, 0], [5, 0], [0, 5], [5, 5])])

def stabilita(X, k, prove=25, seme=0):
    """Due metà dei dati a caso, due raggruppamenti: quanto vanno d'accordo?"""
    rr = np.random.default_rng(seme)
    accordi = []
    for _ in range(prove):
        a = rr.permutation(len(X))[:len(X)//2]
        b = rr.permutation(len(X))[:len(X)//2]
        comuni = np.intersect1d(a, b)          # i punti capitati in tutt'e due
        ea = KMeans(k, n_init=10, random_state=0).fit(X[a]).predict(X[comuni])
        eb = KMeans(k, n_init=10, random_state=1).fit(X[b]).predict(X[comuni])
        accordi.append(adjusted_rand_score(ea, eb))
    return np.mean(accordi), np.std(accordi)   # la media da sola nasconde troppo

print(f"{'k':>3}{'silhouette':>12}{'stabilità':>12}{'(fra le prove)':>16}")
for k in range(2, 9):
    e = KMeans(k, n_init=10, random_state=0).fit_predict(X)
    media, disp = stabilita(X, k)
    print(f"{k:3d}{silhouette_score(X, e):12.3f}{media:12.3f}"
          f"{'+/- ' + format(disp, '.3f'):>16}")

# la riga k = 2 dipende dal campione: altre cinque estrazioni
print("\nk = 2 su altre cinque estrazioni degli stessi quattro gruppi:")
for estrazione in range(1, 6):
    r = np.random.default_rng(estrazione)
    Y = np.vstack([r.normal(c, 0.55, (200, 2))
                   for c in ([0, 0], [5, 0], [0, 5], [5, 5])])
    media, disp = stabilita(Y, 2, prove=15)
    print(f"  estrazione {estrazione}:  {media:.3f} +/- {disp:.3f}")
```

```text
  k  silhouette   stabilità  (fra le prove)
  2       0.508       0.960       +/- 0.197
  3       0.606       0.655       +/- 0.238
  4       0.795       1.000       +/- 0.000
  5       0.676       0.897       +/- 0.075
  6       0.550       0.777       +/- 0.083
  7       0.440       0.699       +/- 0.086
  8       0.318       0.662       +/- 0.099

k = 2 su altre cinque estrazioni degli stessi quattro gruppi:
  estrazione 1:  0.466 +/- 0.500
  estrazione 2:  0.933 +/- 0.251
  estrazione 3:  0.332 +/- 0.472
  estrazione 4:  0.466 +/- 0.500
  estrazione 5:  0.332 +/- 0.472
```

Su dati con quattro gruppi ben separati i due criteri concordano e indicano $k =
4$. La silhouette ha lì il suo massimo, $0{,}795$, e la stabilità raggiunge il
valore pieno, $1{,}000$, segno che due metà indipendenti dei dati hanno prodotto
la stessa partizione sui punti in comune. Quando la struttura c'è e ha la forma
che $k$-means si aspetta, misurarla è facile, e ogni strumento la trova.

Il caso $k = 2$ è una trappola, perché la sua stabilità, $0{,}960$, è quasi pari
a quella del $k$ giusto. A smascherarla serve la dispersione fra le prove. A $k
= 4$ la stabilità è $1{,}000$ con dispersione zero, perché venticinque prove su
venticinque hanno dato esattamente lo stesso risultato. A $k = 2$ la media di
$0{,}960$ viene da prove che variano di $\pm 0{,}197$, e nasconde due esiti
opposti: quasi sempre un accordo pieno, e ogni tanto un disaccordo totale.

La spiegazione sta nella geometria dei dati. Quattro nuvole ai vertici di un
quadrato si possono dividere in due gruppi in due modi con la stessa inerzia,
con un taglio orizzontale o con uno verticale. In questo campione uno dei due
tagli ha un vantaggio minimo, e le due metà, che ereditano in parte questa
preferenza, di solito scelgono lo stesso taglio.

Quel vantaggio, però, dipende dal campione. Sulle altre cinque estrazioni degli
stessi quattro gruppi, in quattro casi su cinque la media di $k = 2$ scende
sotto $0{,}5$ e la dispersione è vicina a $0{,}5$: le due metà scelgono un
taglio o l'altro come se lanciassero una moneta. Il segnale sta nella
dispersione, più che nella media.

È la simmetria a far oscillare la stabilità di $k = 2$, e in questo caso è lei a
salvare l'analisi. Basta però allungare il quadrato in altezza, trasformandolo
in un rettangolo, perché il taglio che separa le due nuvole in basso dalle due
in alto diventi l'unico ottimo. A quel punto il $k = 2$ sbagliato è stabile
quanto il $k = 4$ giusto, e né la media né la dispersione se ne accorgono. [La
stabilità dice se il raggruppamento migliore è unico, ma non dice niente sulla
sua correttezza]{.pt-matita}.

La stabilità serve quindi a scartare i valori instabili, e non a scegliere il
massimo assoluto senza guardare altro. Qui è instabile il $3$, con $0{,}655 \pm
0{,}238$: per dividere in tre parti quattro nuvole simmetriche, l'algoritmo deve
decidere quali due unire, e ogni volta decide in modo diverso.

## Una parentesi sul nome: «non supervisionato»

I metodi di raggruppamento si chiamano «non supervisionati», ma c'è chi sostiene
che questo nome non andrebbe usato. Capire il motivo aiuta a distinguerli dai
metodi che si costruiscono da sé un compito da imparare.

Yann LeCun, fra i pionieri delle reti neurali convoluzionali, ha rinunciato
pubblicamente all'espressione «apprendimento non supervisionato»: in un testo
scritto con Ishan Misra nel 2021 la giudica mal definita e fuorviante
{cite}`lecun2021darkmatter`. Il nome, infatti, suggerisce che l'apprendimento
non usi alcuna supervisione. Nei metodi che interessano a LeCun, però, il
modello impara a prevedere una parte del dato a partire dal resto, ad esempio la
parola coperta in una frase o il pezzo mancante di un'immagine. Un segnale di
correzione quindi c'è, ed è molto più ricco di quello di un'etichetta. Questi
metodi si chiamano auto-supervisionati, e a loro è dedicato il capitolo
{doc}`Auto-supervisione </AutoSupervisione/overview>`.

I metodi di raggruppamento e di riduzione della dimensionalità sono un'altra
cosa. Quando $k$-means sposta un centroide, o la PCA cerca la direzione di
massima varianza, l'obiettivo è una funzione del solo dato, come l'inerzia o
l'errore di ricostruzione, e non un compito di previsione fra parti diverse
dell'input. Il confine fra le due famiglie non è netto, perché anche la PCA si
può leggere come una ricostruzione del dato a partire dal suo codice compresso,
e $k$-means ricostruisce ogni punto con il suo centroide. A tracciare il confine
è il compito: l'auto-supervisione costruisce un bersaglio chiedendo di predire
una parte nascosta dell'input a partire da una parte visibile.

Ne segue che [il nome «non supervisionato» si riserva ai metodi che descrivono
la struttura dei dati]{.pt-matita}, come il raggruppamento, la riduzione della
dimensionalità e la stima di densità, e non a quelli che si costruiscono un
compito di previsione. LeCun e Misra rinunciano al nome per tutti i metodi; il
confine fra descrivere e prevedere è una convenzione, e non è quella che
adottano loro.

## Perché nessun algoritmo di raggruppamento è neutro

Resta una domanda: fra tutti questi voti, qual è quello buono? Alla domanda si
lega un teorema di Jon Kleinberg che riguarda gli algoritmi di raggruppamento, e
non gli indici. Il teorema non esclude che esista un buon indice: Ackerman e
Ben-David hanno mostrato che le tre proprietà su cui si fonda, riformulate per
le misure di qualità di un raggruppamento, non si contraddicono
{cite}`ackerman2008measures`. Il teorema, invece, [esclude che un algoritmo di
raggruppamento possa essere neutro: ogni algoritmo incorpora una scelta, e la
scelta va dichiarata]{.pt-matita}.

Nel 2002 Kleinberg dimostra che tre proprietà, che a chiunque sembrerebbero
il minimo da chiedere a una funzione di raggruppamento, non possono valere tutte
e tre insieme {cite}`kleinberg2002impossibility`. Le tre proprietà sono:

- **invarianza di scala** (*scale invariance*): che le distanze si misurino in
  centimetri o in pollici, i gruppi devono essere gli stessi;
- **ricchezza** (*richness*): cambiando le distanze, l'algoritmo deve poter
  produrre *qualunque* suddivisione dei punti, compresa quella con tutti i punti
  in un gruppo solo e quella con ogni punto separato dagli altri, e non solo un
  sottoinsieme privilegiato di suddivisioni;
- **coerenza** (*consistency*): se i punti di ogni gruppo trovato si avvicinano
  fra loro e i gruppi si allontanano l'uno dall'altro, la risposta non deve
  cambiare, perché rendere più evidente la partizione già scelta non è una buona
  ragione per cambiarla.

La dimostrazione del teorema non passa da nessun algoritmo particolare, ma da un
fatto generale che riguarda le famiglie di suddivisioni che una funzione di
questo tipo può produrre. Kleinberg mostra anche il rovescio del risultato, che
è la parte più istruttiva: rinunciando a una proprietà sola, le altre due si
possono ottenere, e si può scegliere a quale rinunciare.

Per mostrarlo gli basta una sola famiglia di algoritmi, il raggruppamento per
legame singolo, che parte con ogni punto in un gruppo a sé e a ogni passo fonde
i due gruppi più vicini fra loro. Cambiando soltanto la regola d'arresto, cioè
la regola con cui l'algoritmo smette di fondere, si ottengono tre metodi, e
ciascuno soddisfa due proprietà su tre:

- se ci si ferma quando i gruppi sono $k$, si rinuncia alla ricchezza, perché le
  suddivisioni con un numero diverso di gruppi non si possono più ottenere;
- se ci si ferma a una distanza fissa, si rinuncia all'invarianza di scala,
  perché quella distanza è espressa in centimetri, e cambiando unità di misura
  il risultato cambia;
- se ci si ferma a una frazione della distanza massima, si rinuncia alla
  coerenza, perché avvicinare i punti dentro i gruppi e allontanare i gruppi fa
  crescere la distanza massima, e con lei la soglia di arresto: con una soglia
  più alta l'algoritmo può arrivare a fondere gruppi prima separati.

Il primo caso riguarda qualunque metodo che fissi in anticipo il numero di
gruppi, quindi anche $k$-means, che però perde una proprietà in più. Kleinberg
mostra infatti che, per $k \ge 2$ e un numero di punti abbastanza grande, nessun
metodo che scelga $k$ centroidi (fra i punti) e assegni ogni punto al centroide
più vicino soddisfa la coerenza, e $k$-means è fra questi. Avvicinando i punti
dentro i gruppi e allontanando i gruppi l'uno dall'altro, l'ottimo di questi
metodi può cambiare. Delle tre proprietà, $k$-means conserva soltanto
l'invarianza di scala.

Perdere una proprietà sola è dunque una caratteristica del legame singolo con le
sue tre regole d'arresto, e non di tutti i metodi. In definitiva, i metodi noti
non sono approssimazioni imperfette di un metodo ideale che un giorno qualcuno
troverà: ciascuno dichiara, con la sua regola d'arresto o con la sua funzione
obiettivo, a che cosa ha rinunciato.

Porta la firma dello stesso Jon Kleinberg anche il teorema di impossibilità
sull’equità, che il {doc}`capitolo sull'AI responsabile
</AIResponsabile/equita-e-bias>` tratterà: tre criteri ragionevoli di
imparzialità non possono valere insieme, se non in due casi particolari, quando
la previsione è perfetta e quando i gruppi hanno la stessa frequenza di base.
Sono due impossibilità distinte, a una quindicina d’anni di distanza, e i loro
enunciati hanno la stessa forma. In tutti e due i casi la conseguenza pratica è
che la scelta va dichiarata, invece che cercata, perché nessun dato la farà al
posto nostro.

È la stessa conclusione della storia di Plutone: alla fine si vota.

`````{tab} Elementare

```{admonition} Da ricordare
:class: important
- Spesso un raggruppamento non ha una sola risposta giusta: raggruppare i libri
  per genere o per epoca vuol dire rispondere a due domande diverse, e le due
  risposte sono entrambe valide. È la storia di Plutone, la cui sorte è stata
  decisa da una votazione e non da una misura.
- Gli indici interni, come la silhouette, guardano solo la scaffalatura e si
  chiedono se i gruppi sono compatti e ben separati. Gli indici esterni, come
  ARI e NMI, la confrontano con una risposta nota, quando questa esiste.
- Un indice interno può bocciare la risposta giusta. Sulle due lune DBSCAN
  ricostruisce alla perfezione i gruppi veri (ARI $1{,}000$), eppure la
  silhouette preferisce $k$-means, che ha sbagliato ($0{,}486$ contro
  $0{,}331$). La silhouette non misura se un raggruppamento è giusto, ma se è
  fatto di mucchi tondi e ben distanziati: resta un buon arbitro fra
  raggruppamenti fatti tutti di mucchi tondi, ma non fra un raggruppamento così
  e uno che non lo è.
- L'indice di Rand grezzo non parte da zero: due etichettature estratte a caso
  con due gruppi ottengono $0{,}5$, e il valore sale quanto più i gruppi sono
  numerosi e piccoli (con venti gruppi, $0{,}9$). La versione aggiustata, l'ARI,
  toglie l'accordo che si avrebbe per caso e misura quanto di ciò che restava è
  stato guadagnato davvero: vale $1$ per due scaffalature identiche e, in media,
  $0$ sul caso.
- Senza una risposta giusta si può chiedere se il raggruppamento è
  riproducibile: rifallo su due metà dei dati e guarda se i risultati
  coincidono. La prova serve a scartare i numeri di gruppi instabili, e non a
  scegliere il più stabile, perché anche un numero sbagliato può superarla.
- Un metodo di raggruppamento perfetto non esiste, e non è colpa di nessuno: tre
  proprietà minime e ragionevoli non possono valere tutte e tre insieme
  (Kleinberg, 2002). La scelta va quindi dichiarata, perché nessun dato la farà
  al posto nostro.
```

`````

`````{tab} Superiore

```{admonition} Da ricordare
:class: important
- Indici interni: usano solo $\mathbf{X}$ e le etichette assegnate, e premiano
  coesione e separazione. Al loro crescere la silhouette e il Calinski–Harabasz
  aumentano, mentre il Davies–Bouldin, il solo dei tre da minimizzare,
  diminuisce. Presuppongono un'ipotesi geometrica convessa. Fra
  partizioni che la condividono ($k$-means a $k$ diversi) sono il metro giusto;
  su geometrie non convesse, invece, misurano compattezza e separazione, che lì
  non coincidono con la qualità, e favoriscono le partizioni che $k$-means tende
  a produrre. Per le forme non convesse esiste il DBCV, costruito sulla densità.
  Sulle due lune la silhouette dà $0{,}486$ a $k$-means e $0{,}331$ a DBSCAN,
  mentre ARI e NMI di DBSCAN valgono $1{,}000$.
- Indici esterni: confrontano la partizione con una partizione nota e sono
  invarianti rispetto alla permutazione delle etichette. Rand e ARI contano le
  coppie di punti, NMI e AMI misurano l'informazione mutua fra le due
  partizioni. L'indice di Rand grezzo non è corretto per il caso: su etichette
  casuali dà $\mathrm{RI} = 0{,}500$ con due gruppi e $0{,}905$ con venti,
  contro $\mathrm{ARI} \approx 0$. Anche l'NMI sale con il numero di gruppi
  ($0{,}119$ con venti), e la sua versione corretta per il caso è l'AMI.
- Stabilità: si estraggono due sottocampioni, si fanno due adattamenti a $k$
  gruppi e si misura con l'ARI l'accordo sull'intersezione. Il criterio si
  applica senza etichette, e va usato per scartare i $k$ instabili, non per
  scegliere il più stabile. Con un minimo unico dell'inerzia, infatti, ogni $k$,
  giusto o sbagliato, tende a stabilità $1$ al crescere del campione, e solo una
  simmetria dei dati la porta sotto $1$ ($0{,}960$ a $k=2$ contro $1{,}000$ a
  $k=4$ sulle quattro nuvole disposte in quadrato).
- Teorema di impossibilità di Kleinberg {cite}`kleinberg2002impossibility`:
  nessuna funzione di clustering soddisfa insieme invarianza di scala, ricchezza
  e coerenza. Il legame singolo, con tre regole d'arresto diverse, rinuncia a
  una proprietà per volta; $k$-means ne perde due. Nessun algoritmo è quindi
  neutro. Il teorema non dice niente sugli indici, per i quali le stesse
  richieste sono compatibili {cite}`ackerman2008measures`.
- Nome: «non supervisionato» si riserva a raggruppamento, riduzione della
  dimensionalità e stima di densità, che descrivono la struttura dei dati, e non
  all'auto-supervisione, dove un bersaglio esiste e lo costruisce il metodo
  stesso. LeCun e Misra {cite}`lecun2021darkmatter` rinunciano al nome per tutti
  i metodi, perché lo giudicano mal definito; il confine fra descrivere e
  prevedere è una convenzione.
```

`````

Su dati senza etichette, quindi, quello che resta da fare è dichiarare il
criterio, perché i dati non lo contengono. Un criterio dichiarato, però, vale
per i dati su cui lo si è fissato, e {doc}`Quando i dati cambiano
<dati-che-cambiano>` esamina che cosa succede quando a cambiare sono i dati.
