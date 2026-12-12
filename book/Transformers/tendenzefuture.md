---
titolo_ricerca: "Transformer: tendenze di ricerca e limiti aperti"
descrizione: "Dove lavora oggi la ricerca sui Transformer, come si fa pensare
  più a lungo un modello sui problemi difficili e quali limiti restano."
---
# Tendenze e limiti

Prevedere come si evolveranno i Transformer è rischioso, perché in questo campo
una previsione invecchia nel giro di pochi mesi. È più utile descrivere le
direzioni in cui la ricerca lavora oggi e i problemi aperti da cui nascono.
L'architettura funziona su una gamma molto ampia di compiti, dal testo alle
immagini al suono, ma più il modello cresce, più calcolo e memoria richiede.

## Dove punta la ricerca

La ricerca procede oggi in tre direzioni. La prima è l'efficienza: i grandi
modelli consumano molto calcolo e molta memoria, e buona parte del lavoro prova
a ridurne il costo, fino a farli funzionare su un telefono invece che in un
centro di calcolo. La seconda
è la multimodalità, la costruzione di modelli che leggono, guardano e
ascoltano insieme, come l'assistente a cui mostri una foto e rivolgi una
domanda a voce.

La terza direzione è il contesto lungo. Qui la ricerca prova a superare i
limiti dell'architettura stessa, come il costo dell'attenzione piena, in cui
ogni token si confronta con tutti gli altri. Su una sequenza di $n$ token
questo costo cresce come $n^2$: se la lunghezza raddoppia, i confronti
quadruplicano. Per questo si cercano modi meno costosi di far comunicare fra
loro le parti di un testo.

Due tendenze, infine, attraversano tutte queste direzioni: il post-training,
che è diventato una fase standard dell'addestramento, e il calcolo che si
adatta alla difficoltà della domanda.

Tornando alla prima direzione, uno dei metodi per rendere un modello più
efficiente è la distillazione {cite}`hinton2015distilling`. Invece di
alleggerire un modello esistente, la distillazione ne addestra uno nuovo e
piccolo, l'allievo, perché impari da un modello grande, il maestro. L'allievo
non impara soltanto la risposta giusta, ma l'intera distribuzione di
probabilità che il maestro produce ({numref}`fig-distillazione`). La
distribuzione contiene infatti più informazione della sola risposta: le
probabilità piccole dicono quali alternative erano quasi ragionevoli. Il
meccanismo, compresa la
temperatura che rende visibili le probabilità più basse, è spiegato nella
{doc}`sezione sul modello piccolo che imita
</Efficienza/un-modello-piccolo-che-imita>`.

```{figure} ../figures/distillazione-insegnante-allievo.svg
:name: fig-distillazione
:alt: "Un modello maestro, grande, riceve un input e produce non una sola risposta ma una distribuzione di probabilità su tutte le risposte possibili. Un modello allievo, molto più piccolo, viene addestrato a riprodurre quella distribuzione intera invece della sola risposta corretta."
:width: 92%

Il maestro trasmette all'allievo l'intera distribuzione, e non la sola
risposta: la risposta giusta dice soltanto qual è, mentre la distribuzione dice
anche quali errori erano quasi ragionevoli. La temperatura $T$ indicata nel
disegno è l'iperparametro che rende visibili le probabilità piccole.
```

`````{tab} Elementare
Per rimpicciolire un modello, oltre alla distillazione, ci sono altri due modi:
scrivere ogni numero con {doc}`meno cifre </Efficienza/meno-bit>`, oppure
togliere i {doc}`numeri che contano poco </Efficienza/meno-pesi>`. Detti così
sembrano interventi senza conseguenze, ma non lo sono. Se si arrotonda ogni
numero a quattro bit, cioè a soli sedici valori possibili, senza altri
accorgimenti, l'uscita di uno strato si sposta di quasi un quinto. E se a una
rete si tolgono nove pesi su dieci, la rete smette di funzionare finché non la
si riaddestra.

C'è poi una strada che non rimpicciolisce niente: il modello resta grande, ma
per ogni parola ne attiva soltanto una parte. Funziona come una redazione che
affida l'articolo di sport a chi si occupa di sport, invece di farlo rileggere
a tutti: la redazione ha le competenze di tutti i suoi redattori, e su ogni
articolo ne impegna pochi.

Per gestire un contesto lungo, la ricerca prova a far comunicare le parole
senza confrontare ciascuna con tutte le altre, come fanno
l’{doc}`attenzione lineare </AttenzioneLineare/overview>` e i
{doc}`modelli a spazio di stato </StateSpaceModel/overview>`. Una terza strada,
{doc}`FlashAttention </GPU/flash-attention>`, lascia il meccanismo com'è e
cambia il modo di eseguirlo: calcola lo stesso risultato un blocco alla volta,
senza mai scrivere in memoria la tabella intera dei confronti.

Perché un modello possa leggere, guardare e ascoltare insieme, si costruiscono
mappe del significato condivise, in cui la foto di un gatto e la parola «gatto»
finiscono vicine. Per ottenerle si mostrano al modello milioni di immagini,
ciascuna con la sua didascalia, e gli si chiede di tenere vicine le coppie
giuste e lontane quelle sbagliate.

Resta infine il post-training, la fase dell'addestramento con cui si cerca di
rendere i modelli utili e non dannosi.
`````

`````{tab} Superiore
All'efficienza mirano la {doc}`distillazione
</Efficienza/un-modello-piccolo-che-imita>`, la {doc}`quantizzazione
</Efficienza/meno-bit>`, la {doc}`potatura </Efficienza/meno-pesi>` e le
architetture {doc}`mixture of experts <mixture-of-experts>`. La quantizzazione
rappresenta i pesi a 8 o 4 bit invece che a 16; a quattro bit la perdita smette
di essere trascurabile, e servono metodi più elaborati del semplice
arrotondamento. Le
architetture a miscela di esperti attivano, per ogni token, solo una frazione
dei parametri.

Per il contesto lungo si usano le attenzioni {doc}`sparse <confronti>` e
{doc}`lineari </AttenzioneLineare/overview>`, le ottimizzazioni di memoria come
{doc}`FlashAttention </GPU/flash-attention>` e gli {doc}`state space model
</StateSpaceModel/overview>` (Mamba). Sul versante multimodale si costruiscono
spazi di rappresentazione condivisi tra testo, immagini e audio, a partire da
CLIP {cite}`radford2021learning`, addestrato in modo contrastivo su coppie
immagine-didascalia; la {doc}`sezione su un solo spazio per immagini e parole
</VisioneLinguaggio/allineare-due-spazi>` lo costruisce per esteso. Si aggiunge
infine l'allineamento (RLHF, DPO), trattato nella sezione sul
{doc}`post-training <post-training>`.
`````

## Pensare più a lungo sulle cose difficili

Un Transformer standard dedica a ogni token la stessa quantità di calcolo, che
il token sia facile o difficile: se il modello ha sessanta strati, ad esempio,
i passaggi sono sempre sessanta. L'idea di togliere questo vincolo risale al
2018; per anni non ha avuto seguito, e poi è tornata per una strada diversa.

`````{tab} Elementare

Un Transformer è come un palazzo di sessanta piani, con un ascensore che si
ferma a tutti. La domanda sale su un vassoio, con un bigliettino per ogni
parola; a ogni piano qualcuno ci lavora sopra, e dal tetto esce la risposta.
Una domanda come «quanto fa due più due» compie il viaggio intero, e lo stesso
fa un rompicapo da dieci mosse. Noi ci comportiamo in un altro modo: sulle cose
facili rispondiamo di getto, e su quelle difficili ci fermiamo a pensare.

Nel 2018 Mostafa Dehghani e colleghi provarono a ricostruire il palazzo, e
chiamarono il risultato Universal Transformer. Nel palazzo di partenza le
sessanta stanze,
una per piano, sono tutte diverse, e non se ne può aggiungere un paio: il loro
numero è fissato nei muri. Che cosa succederebbe se invece la stanza fosse una
sola, e la domanda ci rientrasse più volte? [Sarebbe la domanda a decidere
quanti giri fare: due per «due più due», venti per il rompicapo]{.pt-matita}. A
ogni giro, poi, ciascun bigliettino può dichiarare «io ho finito»: da quel
momento resta com'è, mentre gli altri continuano a girare.

Nei muri della stanza sola, invece, non è scritto nessun numero massimo di
giri. Per questo la stanza promette di riuscire anche in compiti più lunghi di
tutti quelli visti durante l'addestramento, cioè in compiti che richiedono più
passaggi di lavoro di quanti piani abbia il palazzo.

Al meccanismo manca però ancora qualcosa: un bigliettino che può fermarsi non
ha nessun motivo di farlo, perché girare non costa niente e un giro in più non
fa danno. Per questo all'ingresso della stanza si paga un piccolo pedaggio a
ogni giro, e conviene continuare a girare solo finché la domanda lo merita.

Sulla porta della stanza è scritta una promessa più ambiziosa: con questa
stanza si può risolvere qualunque problema che un computer sappia risolvere, se
si hanno tempo e carta a volontà. La promessa è vera, ma vale a una condizione
che quasi nessuno legge: si devono poter fare tutti i giri che servono, senza
limite. A quella condizione, però, anche il palazzo di sessanta piani mantiene
la stessa promessa, se valgono altre due cose. La prima è che la risposta
uscita dal tetto si possa riportare al pianterreno tutte le volte che si vuole,
come fa un modello che scrive una parola alla volta; la seconda è che le
operazioni si eseguano senza mai arrotondare.

Nei modelli veri, invece, le operazioni sono arrotondate, e allora il palazzo
che risponde dopo un solo passaggio sa fare poco. Ogni passaggio in più, con
la risposta riportata al pianterreno, ne aumenta la potenza, e con abbastanza
passaggi il palazzo arriva a risolvere i problemi risolvibili in un tempo
ragionevole. Conta quindi più il numero di passaggi concessi che la forma
dell'edificio.

La stanza sola, tuttavia, non ebbe seguito. Sessanta giri durano quanto il
passaggio attraverso sessanta stanze, perché il lavoro da fare è lo stesso. Ma
quello che il modello impara sono i mobili di ogni stanza, e qui di stanze da
arredare ce n'è una sola: a parità di lavoro, il modello impara meno. Nel
frattempo, costruire palazzi più alti funzionava benissimo.

L'idea è tornata per una strada inattesa. Anche i modelli che «ragionano» prima
di rispondere lavorano più a lungo sulle domande difficili, ma invece di girare
a porta chiusa scrivono i passaggi su un foglio, una riga alla volta. Ogni riga
va scritta e poi riletta, e questo allunga il lavoro; in compenso questi
modelli si addestrano più facilmente, perché esistono montagne di quaderni con
i passaggi svolti.

Dal 2024 è tornata anche la porta chiusa: alcuni ricercatori addestrano i
modelli a fare i loro giri senza scrivere niente. Quale delle due strade
convenga è una questione ancora aperta, perché ciascuna ha il suo vantaggio: la
porta chiusa non riempie fogli, mentre il foglio lascia una traccia che si può
leggere. Non è detto, però, che la traccia racconti davvero ciò che è successo
nella stanza, e quando lo si è misurato spesso non lo raccontava.

`````

`````{tab} Superiore

L’**Universal Transformer** {cite}`dehghani2019universal` sostituisce gli
$n_{\text{strati}}$ strati distinti con un solo blocco applicato
ricorrentemente in profondità: le iterazioni condividono gli stessi pesi.
L'articolo, del luglio 2018, è stato presentato a ICLR l'anno successivo. Gli
autori dichiarano di voler recuperare il *bias induttivo* della ricorrenza, che
il Transformer aveva abbandonato insieme alla ricorrenza temporale e che è
utile nei compiti a struttura gerarchica e nella generalizzazione a lunghezze
non viste in addestramento.

Al blocco ricorrente gli autori affiancano l’**Adaptive Computation Time** di
Graves {cite}`graves2016adaptive`. A ogni iterazione, per ogni posizione, una
piccola unità emette una probabilità di arresto: le posizioni che si fermano
vengono copiate invariate, mentre le altre continuano a essere aggiornate. Una
penalità sul numero di passi, il *ponder cost*, impedisce al modello di iterare
all'infinito. [In questo modo la quantità di calcolo dipende dall'ingresso,
invece di essere fissata dall'architettura]{.pt-matita}: è ciò che si chiama
**calcolo condizionato** (*conditional computation*).

Gli autori mostrano inoltre che condividere i pesi e iterare rende il modello
**Turing-completo**, ma solo sotto certe ipotesi, e la più importante è che il
numero di passi non sia limitato a priori. Il loro argomento è che un
Transformer standard esegue un numero di passi sequenziali fissato
dall'architettura, mentre la ricorrenza in profondità lo fa dipendere dai dati.

Che il Transformer standard non sia Turing-completo, però, non è un fatto
assodato, perché la letteratura contiene anche il risultato opposto. Pérez,
Barceló e Marinković {cite}`perez2021attention` dimostrano che il Transformer
encoder-decoder con attenzione dura (il massimo dei punteggi al posto della
softmax) è Turing-completo, purché la precisione aritmetica sia arbitraria e il
numero di passi di decodifica illimitato. Quest'ultima ipotesi coincide con la
generazione autoregressiva, cioè con ciò che fanno oggi i modelli a cui si
consente di scrivere finché serve.

I due risultati non si contraddicono, perché partono da ipotesi diverse; in
entrambi, però, la Turing-completezza richiede un numero di passi illimitato.
Ne segue che il numero di passi conta più della condivisione dei pesi, e che
l'espressività di un'architettura non si può separare dalle ipotesi sotto cui
la si studia.

La teoria successiva ha dato a questa conclusione una forma quantitativa. Con
una precisione aritmetica finita, invece, un Transformer di profondità costante
è molto più debole. Se la precisione è logaritmica nel numero di token, il
Transformer si può simulare con circuiti a soglia di profondità costante, la
classe $\mathsf{TC}^0$, e quindi, se $\mathsf{L} \neq \mathsf{P}$, non sa
risolvere con esattezza nemmeno equazioni lineari
{cite}`merrill2023parallelism`.

La catena di pensiero (*chain-of-thought*), cioè la generazione di passi
intermedi prima della risposta, allarga invece l'espressività in proporzione al
numero dei passi. Con $T$ passi, un Transformer di profondità costante,
precisione costante e dimensione d'embedding $O(\log n)$ risolve ogni problema
calcolabile da circuiti booleani di dimensione $T$ {cite}`li2024chain`. Con un
numero polinomiale di passi di decodifica, e sotto una lieve generalizzazione
della pre-normalizzazione, riconosce esattamente i problemi risolvibili in
tempo polinomiale {cite}`merrill2024expressive`. In altri termini, il calcolo
svolto al momento della risposta aumenta l'espressività del modello, e ciascun
passo richiede la generazione di un token.

L'idea del calcolo condizionato è tornata da più parti. Sul versante dei token,
i modelli «ragionanti» descritti nella {doc}`sezione sul post-training
<post-training>` (o1 {cite}`openai2024learning`, settembre 2024; DeepSeek-R1
{cite}`guo2025deepseek`, gennaio 2025) dedicano più calcolo all'inferenza
generando una catena di passi intermedi, e di solito ne generano di più sui
problemi difficili. Sul versante latente, Coconut {cite}`hao2024training`
(dicembre 2024) rimette in ingresso l'ultimo stato nascosto invece di
decodificarlo in una parola. Sullo stesso versante, il modello a profondità
ricorrente di Geiping e colleghi {cite}`geiping2025scaling` (febbraio 2025), da
3,5 miliardi di parametri, itera un blocco al momento dell'inferenza, senza
richiedere dati appositi con catene di passi.

Il calcolo condizionato riemerge anche dentro l'architettura del Transformer.
In Mixture-of-Depths {cite}`raposo2024mixture` (aprile 2024), per ciascuno
strato, un router sceglie con un top-$k$ quali token debbano attraversarlo,
come il router della {doc}`sezione sui modelli a esperti <mixture-of-experts>`:
il calcolo totale resta così fissato, mentre quello dedicato al singolo token
varia.

Il confronto fra la via latente e quella in token è ancora aperto. Il calcolo
latente non produce token da scrivere e rileggere, e le sue iterazioni possono
condividere la KV cache, ma non si può ispezionare. Il calcolo in token genera
più testo, ma si addestra con la supervisione già disponibile e lascia una
traccia leggibile.

Resta poi una domanda distinta: se la traccia sia una descrizione *fedele* del
calcolo svolto, una proprietà che il {doc}`capitolo sull'interpretabilità
</Interpretabilita/overview>` distingue dalla plausibilità. I dati
sperimentali indicano che la fedeltà non è affatto garantita. Le spiegazioni a
catena di pensiero possono travisare la ragione vera di una previsione: quando
il prompt contiene un indizio fuorviante che la catena non nomina, il calo
dell'accuratezza arriva fino a 36 punti percentuali
{cite}`turpin2023unfaithful`. Quanto il modello si appoggi alla catena dipende
molto dal compito, e i modelli più grandi tendono a produrre catene meno fedeli
{cite}`lanham2023faith`. Infine, nei modelli che ragionano, uno studio del 2025
ha osservato che spesso la catena menziona gli indizi effettivamente usati in
meno del 20% dei casi {cite}`chen2025reasoning`.

`````

## I limiti che restano

Accanto agli entusiasmi vanno considerati i limiti, che sono legati l'uno
all'altro. Il primo è il costo: l'addestramento e l'inferenza dei modelli più
grandi richiedono molto calcolo e molta energia {cite}`strubell2019energy`
{cite}`patterson2021carbon`, e chi non dispone di quelle risorse deve lavorare
su scala ridotta.

Il costo cresce con la quantità di dati, e i dati sono il secondo limite. Le
grandi raccolte di testo prese dal web, i *corpora*, potrebbero esaurirsi come
fonte di materiale di qualità, perché i dataset di addestramento crescono più
in fretta della quantità di testo pubblico scritto da persone. Una stima del
2022, rivista nel 2024, colloca fra il 2026 e il 2032 il momento in cui i
modelli saranno addestrati su raccolte grandi quanto tutto quel testo, se le
tendenze restano quelle attuali. Fra le vie d'uscita che lo studio indica ci
sono i dati
sintetici, il trasferimento da domini ricchi di dati e un uso più efficiente
dei dati {cite}`villalobos2022run`. Inoltre i corpora portano con sé le
distorsioni sistematiche dei testi scritti online, i bias, che i modelli
assorbono insieme al resto.

Da quei dati il modello impara a stimare la probabilità di un testo, e da qui
nasce il terzo limite, l'affidabilità. Le allucinazioni, cioè le risposte
fluenti ma false, [hanno una causa nell'obiettivo stesso: il pre-addestramento
premia la verosimiglianza]{.pt-matita}. Per questo il modello non distingue
un'affermazione falsa ma fluente da un fatto, a meno che i dati non gli offrano
un modo di farlo. La valutazione aggrava il problema, perché la maggior parte
dei benchmark assegna zero punti a un «non lo so» e premia così chi tira a
indovinare {cite}`kalai2025hallucinate`. Ridurre le allucinazioni è un
problema aperto, che si affronta con il {doc}`recupero di fonti esterne <rag>`,
con la verifica e con la {doc}`calibrazione </MachineLearning/metriche>`, cioè
con l'accordo fra la sicurezza che il modello dichiara e la frequenza con cui
ha ragione.

Resta infine aperta la questione di che cosa i modelli *capiscano*. Bender e
Koller {cite}`bender2020climbing` sostengono che dalla sola forma del testo non
si possa ricavare il significato. Li e colleghi {cite}`li2023emergent` mostrano
invece che un modello addestrato soltanto su partite di Otello, scritte come
testo, costruisce al proprio interno una rappresentazione della scacchiera, come
racconta la {doc}`sezione sul dibattito </WorldModels/simulatori-e-dibattito>`.
Questo secondo risultato, però, riguarda un gioco con regole fisse e non il
linguaggio naturale, e per questo non chiude la questione. Attribuire ai modelli
intenzioni o ragionamento senza prove resta un errore, e negarglieli senza
prove lo è altrettanto.

## Che cosa c'era prima del Transformer, e che cosa no

Il Transformer riunisce idee che esistevano già. L'attenzione fra le parole
viene dalla traduzione automatica neurale {cite}`bahdanau2015neural`, gli
embedding dalle rappresentazioni distribuite del testo, e la discesa del
gradiente, che aggiorna i parametri un passo alla volta, è ancora più antica.
Nuova, invece, è l'idea del 2017 di fare dell'attenzione l'unico meccanismo con
cui le posizioni comunicano fra loro {cite}`vaswani2017attention`.

Su larga scala [i progressi sono venuti più dalla quantità di calcolo e di dati
che si è potuto impiegare che da componenti nuove]{.pt-matita}. La loss scende
in modo regolare al crescere di parametri, dati e calcolo
{cite}`kaplan2020scaling`, e a parità di calcolo conta il bilanciamento fra
parametri e dati {cite}`hoffmann2022training`, come spiega la {doc}`sezione
sulle leggi di scala <llm>`. Le componenti aggiunte in seguito, dalla KV cache
alla miscela di esperti, dal post-training al retrieval, rispondono per lo più
a limiti che la crescita di scala ha reso evidenti.

`````{tab} Elementare

```{admonition} Da ricordare
:class: important
- La ricerca lavora sull'efficienza, sul contesto lungo e sulla multimodalità.
  Per l'efficienza ci sono la *distillazione*, in cui un allievo impara dal
  maestro, la *quantizzazione*, che scrive ogni numero con meno cifre per far
  stare il modello in un telefono, e i modelli che per ogni parola attivano solo
  una parte di sé. Per il contesto lungo si cercano modi meno costosi di far
  comunicare le parti di un testo, fino ai modelli a spazio di stato; la
  multimodalità vuol dire leggere, guardare e ascoltare con lo stesso
  meccanismo.
- Un Transformer standard dedica lo stesso calcolo a ogni ingresso, facile o
  difficile che sia. Nel 2018 si provò a togliere questo vincolo con una stanza
  sola, attraversata più volte, in cui ogni parola ha il diritto di dire «io ho
  finito» e fermarsi. L'idea allora non ebbe seguito, ed è tornata attuale
  dalla parte opposta: i modelli che ragionano dedicano più calcolo alle domande
  difficili scrivendo i passaggi, invece di girare a porta chiusa. La porta
  chiusa non riempie fogli; il foglio lascia una traccia da leggere, che però
  spesso non racconta ciò che è successo davvero nel calcolo.
- I limiti sono strutturali: i costi di calcolo e di energia, i dati di qualità
  che potrebbero esaurirsi, i bias contenuti nei dati e il fatto che un modello
  addestrato a stimare ciò che è probabile non ha, di per sé, un modo di
  distinguere il probabile dal vero. Il dibattito su che cosa questi modelli
  «capiscano» resta aperto.
- Il Transformer riunisce idee che esistevano già (l'attenzione viene dalla
  traduzione automatica), e i progressi degli ultimi anni sono venuti più dalla
  quantità di calcolo e di dati che si è potuto impiegare che da componenti
  nuove.
```

`````

`````{tab} Superiore

```{admonition} Da ricordare
:class: important
- Le direzioni di ricerca sono l'efficienza (distillazione, quantizzazione a 8
  o 4 bit, potatura, architetture a miscela di esperti che attivano solo una
  frazione dei parametri per token), il contesto lungo (attenzioni sparse e
  lineari, ottimizzazioni di memoria come FlashAttention, *state space model*)
  e la multimodalità (spazi di rappresentazione condivisi fra testo, immagini e
  audio). A queste si aggiunge l’allineamento (RLHF, DPO).
- Il calcolo condizionato all'ingresso: l’*Universal Transformer*
  {cite}`dehghani2019universal` condivide i pesi fra le iterazioni e integra
  l’*Adaptive Computation Time* {cite}`graves2016adaptive`, che a ogni
  iterazione assegna a ciascuna posizione una probabilità di arresto. La
  Turing-completezza che ne segue vale solo sotto certe ipotesi, e la più
  importante è che il numero di passi non sia limitato a priori.
- Lo stesso filone è tornato da due parti. I modelli che ragionano allungano la
  generazione e scrivono i passi, e la teoria lega l'espressività al numero di
  passi {cite}`merrill2024expressive`; il ragionamento latente
  {cite}`hao2024training` itera invece senza scrivere i passi. Scrivere i passi
  richiede token in più, ma lascia una traccia leggibile, che tuttavia non è
  necessariamente fedele al calcolo svolto {cite}`turpin2023unfaithful`.
- I limiti aperti sono il costo quadratico $O(n^2)$ dell'attenzione piena e la
  KV cache, che cresce linearmente con i token generati; i costi di calcolo e di
  energia, i dati che potrebbero esaurirsi e i bias dei dati; e lo scarto fra
  massimizzare la verosimiglianza di una continuazione e stabilire che sia
  vera, uno scarto che la valutazione aggrava premiando chi tira a indovinare
  {cite}`kalai2025hallucinate`.
- Il Transformer riunisce idee preesistenti: l'attenzione viene dalla
  traduzione neurale {cite}`bahdanau2015neural`, mentre è del 2017 l'idea di
  farne l'unico meccanismo di comunicazione fra le posizioni
  {cite}`vaswani2017attention`. I progressi recenti sono venuti più dalla scala
  {cite}`kaplan2020scaling` {cite}`hoffmann2022training` che da componenti
  nuove.
```

`````

Due limiti dell'attenzione piena restano aperti: il costo quadratico nella
lunghezza del testo e la {doc}`KV cache <attenzione-in-pratica>`, cioè la
memoria che conserva le chiavi e i valori dei token già elaborati, che non
smette di crescere. Da qui riparte il {doc}`capitolo sull'attenzione lineare
</AttenzioneLineare/overview>`.
