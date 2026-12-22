---
titolo_ricerca: "Knowledge graph: i fatti come archi"
descrizione: "Come funziona un knowledge graph: le triple come fatti, il lavoro
  di costruirlo, entità e relazioni come punti e frecce, e quando conviene
  usarlo."
---
# Fatti come archi: i knowledge graph

Nel maggio del 2012 Google annuncia una modifica al suo motore di ricerca e la
accompagna con uno slogan che conta più della modifica stessa: *things, not
strings* («cose, non stringhe»). Fino ad allora cercare «Torino» voleva dire
chiedere al motore le pagine che contenevano quella sequenza di sei caratteri.
Da quel momento il motore cerca di sapere anche che cosa sia Torino: che è una
città, che si trova in Italia, che ha un fiume, un sindaco e una squadra di
calcio, e che il nome «Torino» può indicare anche quella squadra.

Una struttura di questo tipo, però, era già comparsa più volte. Negli
anni Sessanta erano nate le reti semantiche di Ross Quillian, schemi in cui i
concetti sono punti e le linee che li uniscono dicono «è un», «ha un», «si trova
in». Nel 1984 era partito Cyc, il progetto in cui squadre di persone scrivevano
a mano, un fatto alla volta, le ovvietà che tutti sanno e nessuno scrive («la
pioggia bagna», «chi dorme ha gli occhi chiusi»). Nel 2001 Tim Berners-Lee aveva
proposto il web semantico, con l'obiettivo di rendere le pagine leggibili non
solo dalle persone ma anche dai programmi. Da qualche anno esistevano anche
grafi di fatti estratti automaticamente da Wikipedia: DBpedia e YAGO sono del
2007. La novità era usarne uno in un motore di ricerca consultato ogni giorno
da centinaia di milioni di persone.

A differenza dei grafi di utenti, di atomi o di articoli, un knowledge graph ha
nodi di tipi diversi, e ogni arco porta il nome della relazione che
rappresenta.

## Una tripla è un fatto

`````{tab} Elementare

Un **knowledge graph** è un grafo in cui su ogni arco è scritta la relazione
che lega le due cose collegate: «si trova in», «è capitale di», «ha diretto».
L'unità elementare di questo grafo è una piccola frase di tre parti, come
queste:

> (Torino, si-trova-in, Piemonte) · (Torino, attraversata-da, Po) ·
> (Po, sfocia-in, Adriatico)

Le tre parti sono, in quest'ordine, il soggetto, la relazione e l'oggetto, e
l'ordine conta: «Piemonte si-trova-in Torino» sarebbe un altro arco, e per
giunta falso. Questa piccola frase si chiama **tripla**.
Migliaia di triple messe insieme formano un grafo in cui i nodi sono cose
(persone, luoghi, film, proteine, prodotti) e gli archi sono fatti. Le cose
rappresentate dai nodi si chiamano **entità**: qui la parola indica
semplicemente una cosa, qualunque essa sia. Poiché i nodi sono di tipi
diversi, e lo stesso vale per gli archi, un grafo così si dice **eterogeneo**.

Alle triple si affianca di solito un regolamento, che dice che cosa è un caso
particolare di che cosa (Torino è una città, una città è un luogo abitato, un
luogo abitato è un luogo) e fra quali cose può stare una relazione
(«sindaco-di» parte da una persona e arriva a un luogo abitato). Il regolamento
serve a scartare le triple che non rispettano le regole (nessuno è sindaco di
un fiume) e a ricavare fatti che nessuno ha scritto: se Torino è una città,
allora è anche un luogo, e non c'è bisogno di scrivere quell'arco.

C'è poi una distinzione che sembra filosofica, e che invece decide come si
progetta tutto il resto. In un knowledge graph [un arco che manca dice «non lo
so», e non «è falso»]{.pt-matita}. Nessuno ha scritto tutti i fatti veri del
mondo, e nessuno lo farà mai; per questo, se nel grafo manca la tripla (Torino,
gemellata-con, Salt Lake City), il grafo non sta smentendo il gemellaggio: su
quel fatto tace.

La stessa distinzione decide anche come si addestra un modello che impari a
indovinare i fatti mancanti, cioè gli archi veri che nessuno ha ancora scritto.
Per imparare a distinguere il vero dal falso, un modello ha bisogno di esempi
dell'uno e dell'altro. In un knowledge graph gli esempi di fatti veri
abbondano, mentre di fatti falsi non ce n'è nemmeno uno, perché nessuno si
mette a scrivere le cose che non sono successe.

`````

`````{tab} Superiore

Un knowledge graph è un insieme di triple
$\mathcal{G} \subseteq \mathcal{E} \times \mathcal{R} \times \mathcal{E}$, dove
$\mathcal{E}$ è l'insieme delle entità e $\mathcal{R}$ quello dei tipi di
relazione. Si tratta di un **multigrafo diretto etichettato**: fra due entità
possono esistere più archi, con relazioni diverse, e la direzione conta ($r$ e
la sua inversa sono relazioni distinte).

Alle triple si associa di solito uno schema, detto anche ontologia, formato da
una gerarchia di tipi (`Città` è un `LuogoAbitato`, che è un `Luogo`) e dai
vincoli di dominio e di codominio di ogni relazione (`sindaco-di` va da una
`Persona` a un `LuogoAbitato`). Lo schema ha due usi pratici: validare le
triple che entrano nel grafo e permettere l'inferenza per ereditarietà, cioè
dedurre triple non scritte da quelle scritte.

La proprietà semantica decisiva è l’**ipotesi di mondo aperto** (*open world
assumption*): [la mancanza di una tripla non equivale alla sua
negazione]{.pt-matita}. Ne segue che il problema naturale su un knowledge
graph, la link prediction, non è una classificazione binaria ordinaria: si
dispone soltanto di esempi positivi, e gli insiemi di addestramento e di
valutazione vanno costruiti di conseguenza.

Il protocollo di valutazione standard procede così. Per ogni tripla di test
$(h, r, t)$ si sostituisce la coda con ciascuna entità $e \in \mathcal{E}$, si
ordinano i candidati secondo il punteggio $f(h, r, e)$ e si registra la
posizione $\mathrm{rank}$ della coda vera; lo stesso si fa con la testa. Su un
insieme $\mathcal{T}$ di interrogazioni si riporta anzitutto la media dei
reciproci delle posizioni (*mean reciprocal rank*), $\mathrm{MRR} =
\frac{1}{|\mathcal{T}|}\sum_{q \in \mathcal{T}} 1/\mathrm{rank}_q$. Si riporta
poi la frazione $\text{Hits@}k$ di interrogazioni con $\mathrm{rank}_q \le k$,
dove di solito $k$ vale 1, 3 o 10. Per entrambe, un valore più alto indica un
modello migliore. Nell'impostazione *filtrata* si tolgono dalla graduatoria le
altre entità che formano triple vere già note, perché un modello che mette al
primo posto un'altra risposta giusta non va penalizzato
{cite}`bordes2013translating`.

Nella pratica il protocollo ha mostrato due debolezze. La prima riguarda i
banchi di prova: in FB15k e WN18 molte triple di test erano l'inversa di una
tripla di addestramento. Una regola banale, che si limita a rovesciare le
triple note, metteva quindi la risposta giusta al primo posto nel 95% dei casi
su WN18 e nel 66% su FB15k, alla pari con i modelli migliori di allora. Le
versioni ripulite FB15k-237 e WN18RR sono nate per eliminare questa scorciatoia
{cite}`toutanova2015observed,dettmers2018convolutional`.

La seconda debolezza riguarda i pareggi. Se un modello assegna a molte entità
lo stesso punteggio, il più alto, la risposta vera finisce al primo posto ogni
volta che i pari merito si risolvono a suo favore; per questo la posizione va
calcolata dichiarando dove si colloca la risposta vera fra i pari (in testa, in
coda o a caso). Ad esempio, Sun e colleghi hanno trovato modelli (ConvKB e
CapsE) che su FB15k-237 assegnavano alla tripla vera lo stesso punteggio di 125
e di 197 candidate in media, e dovevano a questo una parte del vantaggio
pubblicato {cite}`sun2020reevaluation`.

`````

## Costruirlo è il lavoro

Prima di poterlo interrogare, un knowledge graph va costruito, e [costruirlo
è il passo più costoso: i modelli che vi si applicano sono la parte più
piccola del costo complessivo]{.pt-matita}. Il percorso che porta da una
raccolta di testi a un grafo di fatti si compone di quattro fasi.

La prima fase consiste nel trovare i nomi: individuare nel testo le parti che
nominano qualcosa. È il **riconoscimento di entità nominate** (*named entity
recognition*, NER), di cui si occupa la sezione
{doc}`POS tagging ed entità </NaturalLanguageProcessing/etichettare-sequenze>`.

La seconda fase stabilisce *quale* cosa indica il nome. Quando in una
frase si trova «Torino», non si sa ancora se si tratti della città, della
squadra, di un comune omonimo in un altro paese o di una persona con quel
cognome. A deciderlo è il resto della frase: «Torino ha battuto la Juve» e
«Torino è bagnata dal Po» parlano di due nodi diversi. L'operazione che associa
un nome al nodo giusto si chiama **collegamento delle entità** (*entity
linking*).

La terza fase, che in pratica è la più costosa, è speculare alla seconda:
capire che «F.C. Juventus», «Juventus Football Club» e «la Juve»
corrispondono a un nodo solo, e che due schede
prodotto con nomi diversi descrivono lo stesso oggetto. Si chiama **risoluzione
delle entità** (*entity resolution*) e consiste nell'eliminare i doppioni su
una scala enorme: chi mantiene un knowledge graph vi dedica gran parte del
proprio lavoro.

L'ultima fase è l’**estrazione di relazioni** (*relation extraction*): dedurre
dal testo che fra due entità esiste un certo legame. Oggi questo compito si
affida spesso a un grande modello di linguaggio, con i problemi di affidabilità
già discussi nella {doc}`sezione sui limiti dei modelli di linguaggio
</Transformers/tendenzefuture>`: un modello che inventa una tripla plausibile
ma falsa la inserisce nel grafo con la stessa sicurezza con cui inserisce
quelle vere.

## Entità come punti, relazioni come frecce

Un grafo di fatti si può interrogare come un database, e per molte domande
questa è la scelta giusta. Per prevedere i fatti mancanti, però, bisogna
rappresentarlo con dei numeri, e qui torna un'idea già incontrata a proposito
delle parole: assegnare a ogni oggetto un vettore, il suo embedding.

`````{tab} Elementare

Nel capitolo sul linguaggio ogni parola era diventata una fila di numeri, cioè
un punto su una mappa, come una città, e le parole di significato simile
finivano vicine fra loro. Anche gli spostamenti sulla mappa avevano un senso:
il passo che porta da «uomo» a «donna» porta, più o meno, anche da «re» a
«regina».

In un grafo di fatti quello spostamento diventa la regola. Ogni entità è un
punto e ogni relazione è una freccia, sempre la stessa per tutte le coppie che
la relazione lega. Per ogni fatto vero, partendo dal soggetto e seguendo la
freccia si deve arrivare vicino all'oggetto: da «Roma», con la freccia
«capitale-di», si arriva vicino a «Italia»; la stessa freccia, partendo da
«Parigi», porta vicino a «Francia». Prevedere un fatto mancante diventa allora
un calcolo: prendi «Lisbona», applica la freccia «capitale-di» e guarda quale
entità è più vicina al punto in cui sei arrivato.

Per sistemare punti e frecce bisogna poter dire al modello «questo sì,
quest'altro no», e qui torna il problema degli esempi falsi, che nel grafo non
ci sono: i «no» si fabbricano guastando i fatti veri. Da (Roma,
capitale-di, Italia), sostituendo una delle due estremità con un'entità pescata
a caso, si ottiene (Roma, capitale-di, Portogallo), che quasi certamente è
falsa. Chiediamo al modello che il fatto vero cada più vicino del suo gemello
guastato, con uno scarto di almeno una misura fissata in partenza.

Il modello, però, trova da solo una scorciatoia: allargare la mappa. Se tutti i
punti si allontanano fra loro, il piccolo vantaggio che il fatto vero aveva già
cresce fino a diventare lo scarto richiesto, senza che nessuna freccia sia
stata puntata meglio. Per questo, a ogni passata, i punti vengono riportati
tutti alla stessa distanza dal centro.

Una freccia, però, non sa rappresentare tutti i fatti. Il primo caso riguarda
le relazioni che legano un'entità a molte altre. Una freccia porta da un punto
a un solo punto, mentre «ha-recitato-in» lega un attore a decine di film, e il
modello rimedia ammucchiando quei film nello stesso punto, dove diventano
indistinguibili.

Anche le relazioni che valgono nei due sensi creano un problema: l'Italia
«confina-con» la Francia, e la Francia confina con l'Italia. La stessa freccia
dovrebbe portare dall'Italia alla Francia e riportare indietro, e l'unica
freccia che ci riesce è quella di lunghezza zero, che lascia i due paesi nello
stesso punto.

Infine ci sono le relazioni che si ereditano lungo una catena: se sei
antenato di mio nonno, sei antenato anche mio. Qui la stessa freccia deve
valere sia per un passo sia per due, ma una freccia che sposta di tre, percorsa
due volte, sposta di sei: di nuovo, l'unica freccia possibile è quella di
lunghezza zero.

Concatenare frecce *diverse*, invece, si può: «fratello-di» seguita da
«madre-di» dà «zio-di», e per ottenere quest'ultima freccia basta sommare le
altre due. La somma, però, non tiene conto dell'ordine: «madre-di» seguita da
«fratello-di» dà di nuovo «madre-di» (la madre di tuo fratello è tua madre),
eppure le due frecce sommate sono le stesse. E smette di funzionare quando
anche il risultato deve essere la stessa freccia di partenza, come in
«antenato-di».

Da questi limiti è nata una lunga serie di modelli che sostituiscono la freccia
con un'altra trasformazione, e ciascuno rimedia a un caso ma ne perde un altro.
La trasformazione più riuscita è la rotazione: invece di spostare il punto, lo
si fa girare attorno al centro. Due quarti di giro fanno mezzo giro, quindi le
catene di relazioni diverse si compongono come prima; e mezzo giro fatto due
volte riporta al punto di partenza, come richiede «confina-con». Anche la
rotazione, però, porta in un punto solo, e i film dello stesso attore restano
ammucchiati. [E nemmeno la rotazione riesce a esprimere l'ereditarietà lungo la
catena]{.pt-matita}, perché l'unico giro che, fatto due volte, equivale a sé
stesso è il giro nullo. Per l'ereditarietà servono modelli in cui un'entità
diventa una scatola capace di contenerne altre, come la scatola «città» dentro
la scatola «luogo»: un modo molto più naturale di dire «è un caso particolare
di».

C'è infine una strada del tutto diversa: portare su un grafo di fatti il
passaparola fra vicini. Qui però gli archi non sono tutti uguali, e un
bigliettino che arriva lungo un arco «è nato a» non va letto come uno che
arriva lungo un arco «ha diretto». Serve quindi una ricetta di riscrittura per
ogni tipo di arco, e con mille tipi di arco ne servirebbero mille. Per non
doverle preparare tutte, ogni ricetta si ottiene mescolando poche ricette di
base. Con il passaparola la fila di numeri di un'entità si calcola da ciò che
le sta intorno, invece di essere imparata a memoria. Questo vantaggio ha però un
limite: se l'entità non porta con sé niente di proprio, il suo punto di
partenza resta imparato a memoria come prima, e per un'entità appena arrivata
non si può calcolare niente.

`````

`````{tab} Superiore

Rispetto al message passing la notazione cambia in parte: nelle formule di
TransE $\mathbf{h}$, $\mathbf{r}$ e $\mathbf{t}$ indicano la testa, la relazione
e la coda di una tripla. Gli stati nascosti del message passing ricompaiono con
R-GCN, e si riconoscono dal pedice del nodo e dall'apice dello strato
($\mathbf{h}_v^{(l)}$).

**TransE** {cite}`bordes2013translating` rappresenta ogni entità con un vettore
$\mathbf{e} \in \mathbb{R}^d$ e ogni relazione con un vettore
$\mathbf{r} \in \mathbb{R}^d$, interpretato come una traslazione, e richiede
che per ogni tripla vera $(h, r, t)$ valga

$$
\mathbf{h} + \mathbf{r} \approx \mathbf{t} .
$$

La funzione di punteggio è la distanza cambiata di segno,
$f(h,r,t) = -\lVert \mathbf{h} + \mathbf{r} - \mathbf{t} \rVert$, così che un
punteggio alto indichi una tripla plausibile. Il modello si addestra con una
*margin ranking loss*, che chiede alle triple vere di trovarsi a una distanza
minore di quella delle triple false, di almeno un margine $\gamma$:

$$
\mathcal{L} = \sum_{(h,r,t) \in \mathcal{G}} \; \sum_{(h',r,t') \in S'_{(h,r,t)}}
\big[\, \gamma - f(h,r,t) + f(h',r,t') \,\big]_+ .
$$

Il grafo contiene soltanto triple vere, e per l'ipotesi di mondo aperto quelle
assenti non si possono considerare false. I negativi si fabbricano quindi
corrompendo le triple vere, perché una tripla corrotta a caso è quasi
certamente falsa: si sostituisce una sola delle due estremità con un'entità
estratta a caso, mai tutte e due. Per questo l'insieme dei
negativi $S'_{(h,r,t)}$ porta in pedice la tripla positiva da cui nasce, invece
di essere un unico insieme globale. Il procedimento è l'equivalente, per i
grafi, del *negative sampling* di word2vec {cite}`mikolov2013distributed`, e la
somiglianza ha una ragione precisa: entrambi trasformano un problema con soli
esempi positivi in un problema di discriminazione.

Un altro vincolo sembra un dettaglio di implementazione, ma riguarda il
modello stesso: gli embedding delle entità vanno rinormalizzati a
$\lVert \mathbf{e} \rVert_2 = 1$, e nell'algoritmo dell'articolo originale
questa operazione sta all'inizio di ogni iterazione, non alla fine
dell'addestramento. Senza la rinormalizzazione il modello ha una scappatoia
banale: far crescere le norme finché la loss scende, senza che nessuna
relazione sia stata imparata.

Nemmeno i limiti della traslazione dipendono dall'implementazione: riguardano
ciò che il modello può esprimere. Le relazioni uno-a-molti e molti-a-uno non
sono rappresentabili: se $(h, r, t_1)$ e $(h, r, t_2)$ sono entrambe vere,
TransE impone $\mathbf{t}_1 \approx \mathbf{t}_2$, cioè fa collassare entità
distinte. Le relazioni simmetriche ($r(a,b) \Leftrightarrow r(b,a)$) richiedono
$\mathbf{r} \approx -\mathbf{r}$, cioè $\mathbf{r} \approx \mathbf{0}$, e con
la relazione annullata collassano anche le due entità. Lo stesso accade alle
relazioni riflessive.

Resta da discutere un caso, sul quale la presentazione più diffusa di TransE
individua il limite sbagliato. Una traslazione rappresenta senza difficoltà la
composizione: se dalla coppia di fatti $r_1(a,b)$ e $r_2(b,c)$ deve seguire
$r_3(a,c)$, basta porre $\mathbf{r}_3 = \mathbf{r}_1 + \mathbf{r}_2$. Per
questo, nella tassonomia diventata standard con RotatE {cite}`sun2019rotate`,
TransE risulta capace di composizione, di inversione e di antisimmetria, e
incapace della sola simmetria. Ciò che TransE non rappresenta è il caso
particolare in cui le tre relazioni coincidono, cioè la **transitività**
(`antenato-di`, `parte-di`, e `sottoclasse-di`, che non manca in nessun grafo
con un'ontologia). In quel caso servirebbero insieme $\mathbf{a} + 2\mathbf{r}
\approx \mathbf{c}$ e $\mathbf{a} + \mathbf{r} \approx \mathbf{c}$, cioè ancora
una volta $\mathbf{r} \approx \mathbf{0}$. Alla somma sfugge anche l'ordine:
`fratello-di` seguita da `madre-di` dà `zio-di`, `madre-di` seguita da
`fratello-di` dà di nuovo `madre-di`, ma il vettore composto è lo stesso.

[I modelli successivi della famiglia coprono altre proprietà, ma non la
transitività]{.pt-matita}. Nei modelli bilineari diagonali come DistMult
{cite}`yang2015embedding` il punteggio è
$f(h,r,t) = \sum_{k} h_k r_k t_k$, una forma bilineare con matrice
diagonale $\mathrm{diag}(\mathbf{r})$. Poiché scambiando $\mathbf{h}$ e
$\mathbf{t}$ il punteggio resta identico, questi modelli sono simmetrici per
costruzione, e perdono l'antisimmetria e l'inversione di cui TransE era
capace. ComplEx {cite}`trouillon2016complex` porta gli embedding in
$\mathbb{C}^d$ e usa il punteggio
$f(h,r,t) = \mathrm{Re}\big(\sum_k h_k r_k \bar{t}_k\big)$. Il coniugato
$\bar{t}_k$ rompe la simmetria, la parte immaginaria di $\mathbf{r}$ regola
quanto la relazione è antisimmetrica, e l'inversa di una relazione si ottiene
coniugandone il vettore. Nella stessa tassonomia la composizione resta esclusa
sia per DistMult sia per ComplEx.

Infine RotatE rappresenta ogni relazione come una rotazione componente per
componente, con punteggio $f(h,r,t) = -\lVert \mathbf{h} \odot \mathbf{r} -
\mathbf{t} \rVert$, dove $\odot$ è il prodotto elemento per elemento e $r_k =
e^{\mathrm{i}\theta_{r,k}}$. In questo modello la simmetria corrisponde ad
angoli $\theta_{r,k} \in \{0, \pi\}$, l'antisimmetria ad averne almeno uno
diverso da questi, l'inversa al coniugato e la composizione alla somma degli
angoli, e le quattro proprietà coesistono. La somma degli angoli, però, come
quella dei vettori di TransE, non distingue l'ordine della composizione.
Restano fuori anche le relazioni uno-a-molti, perché anche una rotazione porta
ogni testa in un punto solo, e la transitività, per lo stesso motivo algebrico:
una rotazione di modulo uno che, applicata due volte, deve dare sé stessa è
l'identità, e la relazione torna a non spostare niente. Le gerarchie richiedono
famiglie di modelli di altro tipo, in cui un'entità non è un punto ma un
oggetto capace di contenerne un altro (ordini parziali, scatole), oppure è un
punto, ma di uno spazio iperbolico, dove un albero trova posto con poca
distorsione.

Quanto al numero di parametri, con embedding di dimensione $d$, TransE e
DistMult ne hanno $d(|\mathcal{E}| + |\mathcal{R}|)$, tutti reali; ComplEx il
doppio, perché ogni componente è complessa; RotatE
$2d|\mathcal{E}| + d|\mathcal{R}|$, perché di una rotazione basta conservare
l'angolo. Il modello bilineare pieno, che usa per ogni relazione una matrice
$d \times d$ di cui DistMult conserva la sola diagonale, ne ha invece
$d|\mathcal{E}| + d^2|\mathcal{R}|$.

I quattro modelli si addestrano anche in modi diversi: TransE e DistMult con la
*margin ranking loss* di TransE, ComplEx con la perdita logistica su triple
vere e corrotte, RotatE con un campionamento dei negativi che pesa ogni tripla
corrotta a seconda di quanto il modello stesso la ritiene plausibile
(*self-adversarial*), così che i negativi ormai facili smettano di contare.

L'ultima via è quella del message passing. **R-GCN**
{cite}`schlichtkrull2018modeling` estende il message passing ai grafi
eterogenei in modo diretto, con una matrice di pesi per ogni tipo di relazione:

$$
\mathbf{h}_v^{(l+1)} = \sigma\!\Big( \mathbf{W}_0^{(l)} \mathbf{h}_v^{(l)} +
\sum_{r \in \mathcal{R}} \sum_{u \in \mathcal{N}_v^{r}}
\frac{1}{c_{v,r}} \mathbf{W}_r^{(l)} \mathbf{h}_u^{(l)} \Big),
$$

dove $\mathcal{N}_v^{r}$ è l'insieme dei vicini di $v$ raggiunti da archi di
tipo $r$ e $c_{v,r}$ è una costante di normalizzazione (tipicamente
$|\mathcal{N}_v^{r}|$). Il problema evidente è il numero di parametri, che
cresce con il numero di relazioni: un grafo con mille tipi di arco
richiederebbe mille matrici. Lo si tiene sotto controllo imponendo che le
$\mathbf{W}_r$ siano combinazioni di poche matrici di base comuni a tutte le
relazioni, una forma di condivisione dei pesi fra relazioni diverse.

Rispetto a TransE, la differenza è che qui l'embedding di un'entità si calcola
dal suo vicinato, invece di essere una riga di una tabella: è la stessa
differenza che separa DeepWalk dalle GNN, vista nella {doc}`sezione «Il mondo
come grafo» </GraphNeuralNetwork/dati-a-grafo>`. Il vantaggio
dell'induttività, però, si ottiene solo se i nodi hanno feature proprie da cui
partire. Nell'articolo originale le entità non ne hanno, e lo stato iniziale è
a sua volta un embedding appreso per ciascuna entità: senza quella riga di
tabella, un'entità mai vista resta esclusa, come in TransE.

`````

## Rispondere navigando

Prevedere i fatti che nessuno ha scritto è già un risultato utile, ma resta da
capire a che cosa serva un grafo di fatti quando deve rispondere a una domanda
che arriva dall'esterno. Rispetto a un archivio di documenti, un grafo sa fare
tre cose che l'archivio non sa fare.

Il primo vantaggio è la capacità di comporre più fatti. Se il grafo contiene,
ad esempio, «il regista di questo film è X» e «X è nato in questa città», alla
domanda «in che città è nato il regista di questo film» si risponde percorrendo
due archi. Su un archivio di testi, invece, il modo usuale di rispondere è
cercare i brani più simili alla domanda e passarli a un modello di linguaggio.
Il primo dei due passi è il retrieval denso della {doc}`sezione su retrieval e
RAG
</Transformers/rag>`, in cui i brani non si confrontano parola per parola:
ciascuno viene trasformato in un vettore, e si cercano i vettori più vicini a
quello della domanda.

Se nessun documento contiene entrambi i fatti, la ricerca per somiglianza di
solito non fornisce al modello tutti e due i brani, perché ciascuno somiglia
alla domanda solo per metà, e il modello non può combinare un fatto che non ha
ricevuto. Il recupero in più passi, che usa la prima risposta per guidare la
ricerca successiva, rimedia in parte, ma ogni passo aggiunge un punto in cui il
recupero può sbagliare.

Il secondo vantaggio è che il cammino percorso è anche la spiegazione della
risposta. Una ricerca per somiglianza restituisce tre paragrafi e una risposta,
e per verificarla bisogna leggere i paragrafi. [Una risposta ottenuta
navigando nel grafo restituisce invece la catena di fatti che l'ha prodotta, e
ogni anello della catena si può controllare separatamente]{.pt-matita}. In un
dominio in cui un errore è grave (clinico, legale, finanziario), questa è una
differenza qualitativa.

Il terzo vantaggio, che spesso si dimentica, è forse il più pratico: la
possibilità di rispondere alle domande che chiedono di contare. A una domanda
come «quanti registi italiani hanno girato almeno tre film ambientati a Napoli»
non sanno rispondere in modo affidabile né un modello di linguaggio né un
sistema di ricerca per somiglianza: serve un'interrogazione a una struttura
ordinata, come un grafo di fatti, su cui eseguire il conteggio. Il numero che
ne esce è esatto per i fatti scritti nel grafo, e non comprende quelli che
mancano.

La tecnica che fornisce a un modello di linguaggio documenti recuperati al
momento, invece di affidarsi a ciò che il modello ricorda, si chiama RAG, dalle
iniziali di *Retrieval-Augmented Generation*, «generazione con recupero».
Da qui è nata l'idea, diffusa nei sistemi costruiti attorno ai modelli di
linguaggio, di fare la stessa cosa con un grafo: **GraphRAG**. Nella forma più
semplice, invece di brani di testo si recupera un **sottografo**, cioè la
porzione di grafo che circonda le entità nominate nella domanda, e la si
fornisce al modello insieme alla domanda. Le varianti differiscono per come si
sceglie questa porzione e per come la si riscrive in frasi:
un grafo va infatti trasformato in una sequenza di parole prima di poterlo dare
a un modello che legge testo.

Con lo stesso nome circola anche un'idea diversa: un modello di linguaggio
costruisce il grafo a partire dai documenti, lo divide in comunità di entità e
scrive un riassunto di ciascuna comunità. Lo scopo è rispondere a domande che
riguardano l'intera raccolta («quali sono i temi principali?») invece di un
fatto preciso {cite}`edge2024graphrag`.

## Quando conviene, e quando no

Un knowledge graph è costoso da costruire e costoso da mantenere aggiornato.
Ogni fatto del mondo che cambia è un arco da correggere, e un grafo che nessuno
aggiorna invecchia peggio di un archivio di documenti, perché continua a
sembrare autorevole quando è già falso. Per questo, prima di cominciare, la
domanda da porsi non è se il grafo sarebbe utile, ma chi lo aggiornerà fra due
anni.

Inoltre i grandi modelli di linguaggio hanno assorbito una parte dei compiti
che si affidavano ai grafi di fatti: molte domande fattuali ricevono oggi una
risposta corretta senza che nessun grafo sia stato consultato. Ci sono però
cose che i modelli non offrono, e sono la ragione per cui questa struttura
resta utile: un cammino che si può verificare anello per anello, la possibilità
di contare e quella di dichiarare regole e controllare che nessun fatto le
violi (ad esempio che il sindaco di un luogo debba essere una persona e non
un'altra città, o che nessuno possa essere nato dopo essere morto). [Sono
garanzie, non conoscenza, e sono le garanzie a giustificare il costo di
costruire il grafo]{.pt-matita}.

`````{tab} Elementare

```{admonition} Da ricordare
:class: important
- Un knowledge graph è un grafo di fatti: i nodi sono cose (persone, luoghi,
  film, prodotti) e ogni arco porta un'etichetta che indica la relazione.
  L'unità minima è una piccola frase di tre parti, la tripla: soggetto,
  relazione, oggetto. Con nodi di tipi diversi e archi di tipi diversi è
  un grafo eterogeneo, mentre quelli visti finora avevano nodi tutti
  dello stesso tipo.
- Un arco che manca dice «non lo so», e non «è falso», perché nessuno ha mai
  scritto tutti i fatti veri del mondo. La conseguenza pratica è scomoda: non
  esistono esempi di fatti falsi, e per addestrare un modello bisogna
  fabbricarli guastando i fatti veri, cioè sostituendo una delle due estremità
  con un'entità pescata a caso.
- La parte più costosa del lavoro è costruire il grafo: trovare i nomi nel
  testo, capire di quale Torino si parla, accorgersi che «la Juve» e «Juventus
  Football Club» sono lo stesso nodo ed estrarre dalle frasi i legami fra le
  cose. I modelli che si applicano al grafo sono la parte più piccola del
  lavoro.
- Il modo più semplice di rappresentare il grafo con dei numeri è fare di ogni
  cosa un punto e di ogni relazione una freccia sempre uguale: da «Roma»,
  seguendo la freccia «capitale-di», si arriva vicino a «Italia». Il metodo
  funziona, ma una freccia porta in un solo punto, e quindi non può legare un
  attore a dieci film. Non sa esprimere nemmeno le relazioni che si ereditano
  lungo la catena (se sei antenato di mio nonno, sei antenato anche mio),
  perché lì la freccia dovrebbe valere sia per un passo sia per due, e l'unica
  freccia che ci riesce è quella di lunghezza zero. Da qui è nata una lunga
  serie di modelli che sostituiscono la freccia con una trasformazione più
  flessibile (la più riuscita è la rotazione). Anche una rotazione porta in un
  solo punto, quindi l'attore con dieci film resta un problema. E nessuno di
  questi modelli risolve l'ereditarietà lungo la catena, per la quale servono
  entità fatte a scatola, che stanno l'una dentro l'altra.
- L'altra strada è portare su questo grafo il passaparola della GCN, con una
  ricetta di riscrittura diversa per ogni tipo di arco. In questo modo la fila
  di numeri di un'entità si calcola da ciò che le sta intorno, invece di essere
  imparata a memoria, purché l'entità porti con sé qualcosa di proprio da cui
  partire. Se non lo porta, il punto di partenza resta imparato a memoria come
  prima, e un'entità mai vista resta esclusa.
- Il vantaggio che resta, e che giustifica il costo della manutenzione, sta nel
  mettere insieme più fatti in catena, non nel conoscere i fatti (per questo ci
  sono i modelli di linguaggio). Un grafo permette di mostrare il percorso che
  ha prodotto la risposta, così che sia verificabile, di rispondere a domande
  che chiedono di contare, e di dichiarare regole controllando che nessun fatto
  le violi. Un grafo che nessuno aggiorna invecchia peggio di un archivio di
  documenti, perché sembra ancora autorevole quando è già falso.
```

`````

`````{tab} Superiore

```{admonition} Da ricordare
:class: important
- Un knowledge graph è un multigrafo diretto etichettato, formato da triple
  (soggetto, relazione, oggetto). Ha nodi e archi di tipi diversi, cioè è un
  grafo eterogeneo, a differenza di tutti quelli visti finora.
- Vale l’ipotesi di mondo aperto: un arco che manca equivale a «non lo so», e
  non a «è falso». Ne segue che gli esempi negativi non sono disponibili e vanno
  fabbricati corrompendo le triple vere.
- La costruzione è la parte più costosa: riconoscimento delle entità,
  collegamento (quale Torino?), risoluzione (Juventus e la Juve sono un nodo
  solo), estrazione di relazioni. La parte modellistica viene dopo, ed è la più
  piccola.
- TransE {cite}`bordes2013translating` rappresenta le relazioni come
  traslazioni ($\mathbf{h}+\mathbf{r}\approx\mathbf{t}$), cioè prende sul serio
  l'aritmetica delle analogie del capitolo sul linguaggio. Non rappresenta le
  relazioni uno-a-molti, le simmetriche e le riflessive; rappresenta invece la
  composizione ($\mathbf{r}_3 = \mathbf{r}_1 + \mathbf{r}_2$), senza
  distinguerne l'ordine, mentre la transitività, che ne è un caso particolare,
  costringe a $\mathbf{r} \approx \mathbf{0}$. I modelli successivi (DistMult
  perde antisimmetria e inversione; ComplEx le recupera entrambe, ma la
  composizione resta esclusa sia da DistMult sia da ComplEx; RotatE ha tutte e
  quattro le proprietà, ma anche una rotazione porta ogni testa in un punto
  solo) non risolvono la transitività: per le gerarchie servono
  rappresentazioni di altro tipo, come regioni che si contengono (ordini,
  scatole) o spazi iperbolici, in cui un albero trova posto con poca
  distorsione.
- R-GCN {cite}`schlichtkrull2018modeling` estende il message passing al grafo
  eterogeneo con una matrice di pesi per ogni tipo di relazione, espressa come
  combinazione di matrici di base condivise per evitare che il numero di
  parametri cresca senza controllo.
- Il vantaggio durevole sta nel comporre più fatti, non nel conoscerli (per
  questo ci sono i grandi modelli di linguaggio): presentare il cammino come
  spiegazione, rispondere a domande aggregate e dichiarare vincoli che si
  possono controllare. Il costo è la manutenzione: un grafo non aggiornato
  invecchia peggio di un archivio di documenti, perché sembra ancora
  autorevole.
```

`````

Anche quando si estende la GCN ai tipi di relazione, come fa R-GCN, un'entità
mai vista resta esclusa se non porta con sé niente di proprio, e il problema è
più generale: una rete addestrata guardando il grafo intero non sa che cosa
fare dei nodi che arrivano dopo. Da qui riparte la {doc}`sezione su GraphSAGE e
GAT
</GraphNeuralNetwork/architetture-applicazioni>`.
